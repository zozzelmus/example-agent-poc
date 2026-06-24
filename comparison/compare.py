"""A/B comparison: single one-shot agent vs. the multi-step pipeline.

Runs BOTH projects on the same shared example cases and prints a side-by-side:
- single_agent_baseline      -> one LLM call, group only.
- assignment_group_evaluation_agent (pipeline) -> intake + triage + routing +
  verification + deterministic disposition.

Both are scored against the pipeline project's eval/expected.json. The example
cases live in the pipeline project and are treated as the shared fixtures.

Usage (from the repo root, with GEMINI_MODEL set to a model that has quota):
    python -m comparison.compare --runs 3
    python -m comparison.compare --runs 1        # quick / quota-light
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from collections import Counter
from pathlib import Path

# Make the two sibling projects importable whether this is run as a module
# (`python -m comparison.compare`) or as a script (`python comparison/compare.py`).
_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

# Load the API key from the single repo-root .env so the harness works without a
# manual `set -a && . .env`. (ADK auto-loads .env only for `adk` commands.)
try:
    from dotenv import load_dotenv

    if (_REPO / ".env").exists():
        load_dotenv(_REPO / ".env")
except ImportError:
    pass

from google.adk.runners import InMemoryRunner
from google.genai import types

from single_agent_baseline.agent import root_agent as baseline_agent
from assignment_group_evaluation_agent.agent import root_agent as pipeline_agent

_PIPELINE_PKG = _REPO / "assignment_group_evaluation_agent"
_CASES_DIR = _PIPELINE_PKG / "example_cases"
_EXPECTED = _PIPELINE_PKG / "eval" / "expected.json"


def _load_expected() -> list[dict]:
    return json.loads(_EXPECTED.read_text(encoding="utf-8"))["cases"]


def _raw_case_text(case_id: str) -> str:
    """The whole raw case as a human would paste it: snapshot + note files."""
    base = _CASES_DIR / case_id
    snapshot = json.loads((base / "snapshot.json").read_text(encoding="utf-8"))
    parts = [f"CASE SNAPSHOT:\n{json.dumps(snapshot, indent=2)}"]
    for rel in snapshot.get("attachments", []):
        note = base / rel
        if note.exists():
            parts.append(f"\nATTACHMENT {rel}:\n{note.read_text(encoding='utf-8')}")
    return "\n".join(parts)


def _extract_json(text: str) -> dict:
    for blob in reversed(re.findall(r"\{.*\}", text or "", re.DOTALL)):
        try:
            return json.loads(blob)
        except json.JSONDecodeError:
            continue
    return {}


async def _final_text(runner: InMemoryRunner, app: str, message: str, state_key: str | None) -> dict:
    session = await runner.session_service.create_session(app_name=app, user_id="cmp")
    msg = types.Content(role="user", parts=[types.Part(text=message)])
    final = ""
    async for event in runner.run_async(user_id="cmp", session_id=session.id, new_message=msg):
        if event.is_final_response() and event.content and event.content.parts:
            final = "".join(p.text or "" for p in event.content.parts)
    if state_key:
        s = await runner.session_service.get_session(app_name=app, user_id="cmp", session_id=session.id)
        final = s.state.get(state_key, final)
    return _extract_json(final)


def _mode(values: list):
    present = [v for v in values if v is not None]
    return Counter(present).most_common(1)[0][0] if present else None


async def _evaluate(cases: list[dict], runs: int, pace: float) -> list[dict]:
    base_runner = InMemoryRunner(agent=baseline_agent, app_name="baseline")
    pipe_runner = InMemoryRunner(agent=pipeline_agent, app_name="pipeline")
    results, first = [], True

    for case in cases:
        cid = case["case_id"]
        base_groups, pipe_records = [], []
        for i in range(runs):
            if not first and pace:
                await asyncio.sleep(pace)
            first = False
            print(f"  · {cid} run {i + 1}/{runs}: baseline ...", flush=True)
            b = await _final_text(base_runner, "baseline", _raw_case_text(cid), None)
            base_groups.append(b.get("recommended_group"))
            if pace:
                await asyncio.sleep(pace)
            print(f"  · {cid} run {i + 1}/{runs}: pipeline ...", flush=True)
            p = await _final_text(pipe_runner, "pipeline", f"Route case {cid}.", "disposition")
            pipe_records.append(p)

        pipe_groups = [r.get("assigned_group") for r in pipe_records]
        results.append({
            "case_id": cid,
            "expected_group": case["expected_group"],
            "expected_action": case["expected_action"],
            "baseline_groups": base_groups,
            "baseline_majority": _mode(base_groups),
            "baseline_consistent": len(set(base_groups)) == 1,
            "baseline_pass": _mode(base_groups) == case["expected_group"],
            "pipeline_groups": pipe_groups,
            "pipeline_majority": _mode(pipe_groups),
            "pipeline_actions": [r.get("action") for r in pipe_records],
            "pipeline_priorities": [r.get("priority") for r in pipe_records],
            "pipeline_consistent": len(set(pipe_groups)) == 1,
            "pipeline_pass": _mode(pipe_groups) == case["expected_group"],
        })
    return results


CAPABILITY_MATRIX = [
    ("PII redaction before reasoning",      False, True),
    ("Conflict-of-interest detection",      False, True),
    ("Duplicate / related-case lookup",     False, True),
    ("Severity / priority (P1-P4)",         False, True),
    ("Independent verification",            False, True),
    ("Auto-assign vs. human-review gate",   False, True),
    ("Group-name validation",               False, True),
    ("LLM calls per case",                  "1",   "3"),
]


def _report(results: list[dict], runs: int) -> None:
    print("\n" + "=" * 80)
    print(f"A/B COMPARISON  ({runs} run(s) per case per agent)")
    print("=" * 80)
    bp = pp = 0
    for r in results:
        bp += int(r["baseline_pass"]); pp += int(r["pipeline_pass"])
        bcons = "stable" if r["baseline_consistent"] else "VARIED"
        pcons = "stable" if r["pipeline_consistent"] else "VARIED"
        print(f"\n{r['case_id']}  — expected: {r['expected_group']} | {r['expected_action']}")
        print(f"   baseline : {'PASS' if r['baseline_pass'] else 'FAIL'}  "
              f"{r['baseline_majority']!r} ({bcons})  runs={r['baseline_groups']}")
        print(f"   pipeline : {'PASS' if r['pipeline_pass'] else 'FAIL'}  "
              f"{r['pipeline_majority']!r} ({pcons})  "
              f"action={r['pipeline_actions']} priority={r['pipeline_priorities']}")

    n = len(results)
    print("\n" + "-" * 80)
    print(f"Group accuracy (majority vote):   baseline {bp}/{n}   pipeline {pp}/{n}")
    print("-" * 80)
    print("\nCapability matrix (what each agent provides):")
    print(f"  {'capability':38s} {'baseline':>10s} {'pipeline':>10s}")
    for name, b, p in CAPABILITY_MATRIX:
        bs = b if isinstance(b, str) else ("yes" if b else "—")
        ps = p if isinstance(p, str) else ("yes" if p else "—")
        print(f"  {name:38s} {bs:>10s} {ps:>10s}")
    print("\nNote: even when both name the right group, the baseline emits ONLY a")
    print("group — no priority, no COI flag, no human-review routing, no validation,")
    print("and it reasons over raw PII.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--pace", type=float, default=8.0)
    args = ap.parse_args()
    cases = _load_expected()
    print(f"Comparing baseline vs pipeline on {len(cases)} cases x {args.runs} runs...\n")
    results = asyncio.run(_evaluate(cases, args.runs, args.pace))
    _report(results, args.runs)
    (_REPO / "comparison" / "last_compare.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWrote {_REPO / 'comparison' / 'last_compare.json'}")


if __name__ == "__main__":
    main()
