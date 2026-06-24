"""End-to-end evaluation harness for the assignment-group pipeline.

Runs the REAL multi-agent pipeline against each example case via an ADK Runner,
extracts the final disposition JSON, and scores it against eval/expected.json.

Supports running each case multiple times (--runs N) to surface non-determinism,
in round-robin order (one run of every case per round) so a mid-eval quota abort
still leaves every case with samples to compare. Results are saved incrementally.

Usage (from the repo root, with GOOGLE_API_KEY set):
    python -m assignment_group_evaluation_agent.eval.run_eval --runs 3
    python -m assignment_group_evaluation_agent.eval.run_eval --case CASE-1002 --runs 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from collections import Counter
from pathlib import Path

from google.adk.runners import InMemoryRunner
from google.genai import types

# Load the API key from the single repo-root .env so the harness works without a
# manual `set -a && . .env`. (ADK auto-loads .env only for `adk` commands.)
try:
    from dotenv import load_dotenv

    _env = Path(__file__).resolve().parents[2] / ".env"  # repo root
    if _env.exists():
        load_dotenv(_env)
except ImportError:
    pass

from assignment_group_evaluation_agent.agent import root_agent

# Errors that mean "rate limited / temporarily unavailable" — worth retrying.
_RETRYABLE = ("RESOURCE_EXHAUSTED", "429", "UNAVAILABLE", "503", "500", "INTERNAL")

_EVAL_DIR = Path(__file__).resolve().parent
_APP = "assignment_group_eval"


def _load_expected() -> list[dict]:
    return json.loads((_EVAL_DIR / "expected.json").read_text(encoding="utf-8"))["cases"]


def _extract_json(text: str) -> dict | None:
    """Pull the last JSON object out of an agent's final response text."""
    if not text:
        return None
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidates = fenced or re.findall(r"(\{.*\})", text, re.DOTALL)
    for blob in reversed(candidates):
        try:
            return json.loads(blob)
        except json.JSONDecodeError:
            continue
    return None


def _retry_delay(err: Exception, attempt: int) -> float:
    """Seconds to wait before the next attempt (honor server hint if present)."""
    m = re.search(r"retry in ([0-9.]+)s", str(err), re.IGNORECASE) or \
        re.search(r"retryDelay['\"]?:?\s*['\"]?([0-9.]+)s", str(err))
    if m:
        return float(m.group(1)) + 1.0
    return min(60.0, 5.0 * (2 ** attempt))  # exponential backoff, capped


async def _pipeline_pass(runner: InMemoryRunner, case_id: str) -> dict:
    session = await runner.session_service.create_session(app_name=_APP, user_id="evaluator")
    message = types.Content(role="user", parts=[types.Part(text=f"Route case {case_id}.")])

    final_text = ""
    async for event in runner.run_async(
        user_id="evaluator", session_id=session.id, new_message=message
    ):
        if event.is_final_response() and event.content and event.content.parts:
            final_text = "".join(p.text or "" for p in event.content.parts)

    refreshed = await runner.session_service.get_session(
        app_name=_APP, user_id="evaluator", session_id=session.id
    )
    disposition_text = refreshed.state.get("disposition", final_text)
    parsed = _extract_json(disposition_text) or {}
    return {
        "assigned_group": parsed.get("assigned_group"),
        "action": parsed.get("action"),
        "priority": parsed.get("priority"),
        "confidence": parsed.get("confidence"),
        "raw": parsed,
    }


class DailyQuotaExhausted(Exception):
    """Raised when the per-day request quota is hit — no point continuing today."""


async def _run_once(runner: InMemoryRunner, case_id: str, max_retries: int = 2) -> dict:
    """Run the full pipeline once, retrying through transient (per-minute) limits.

    A per-DAY quota error aborts the whole evaluation (retrying can't help today).
    """
    for attempt in range(max_retries + 1):
        try:
            return await _pipeline_pass(runner, case_id)
        except Exception as err:  # noqa: BLE001 - we inspect the message to classify
            msg = str(err)
            if "PerDay" in msg or "RequestsPerDay" in msg:
                raise DailyQuotaExhausted(msg[:200]) from err
            retryable = any(tok in msg for tok in _RETRYABLE)
            if not retryable or attempt == max_retries:
                return {"assigned_group": None, "action": None, "priority": None,
                        "confidence": None, "raw": {}, "error": msg[:300]}
            delay = _retry_delay(err, attempt)
            print(f"      (rate-limited; waiting {delay:.0f}s then retrying)", flush=True)
            await asyncio.sleep(delay)


def _mode(values: list) -> object:
    present = [v for v in values if v is not None]
    if not present:
        return None
    return Counter(present).most_common(1)[0][0]


def _summarize(case: dict, attempts: list[dict]) -> dict:
    groups = [a["assigned_group"] for a in attempts]
    actions = [a["action"] for a in attempts]
    majority_group = _mode(groups)
    majority_action = _mode(actions)
    return {
        "case_id": case["case_id"],
        "expected_group": case["expected_group"],
        "expected_action": case["expected_action"],
        "attempts": attempts,
        "majority_group": majority_group,
        "majority_action": majority_action,
        "group_consistent": len(set(groups)) == 1,
        "action_consistent": len(set(actions)) == 1,
        "group_pass": majority_group == case["expected_group"],
        "action_pass": majority_action == case["expected_action"],
    }


async def _evaluate(cases: list[dict], runs: int, pace: float) -> list[dict]:
    """Round-robin: one run of every case per round, repeated `runs` rounds.

    This way, if the per-day quota aborts us early, every case still has samples
    to compare instead of some cases getting 3 runs and others getting none.
    Results are persisted after every successful run.
    """
    runner = InMemoryRunner(agent=root_agent, app_name=_APP)
    incremental = _EVAL_DIR / "last_run.json"
    attempts_by_case: dict[str, list[dict]] = {c["case_id"]: [] for c in cases}

    def snapshot() -> list[dict]:
        return [_summarize(c, attempts_by_case[c["case_id"]])
                for c in cases if attempts_by_case[c["case_id"]]]

    first = True
    for round_no in range(1, runs + 1):
        for case in cases:
            case_id = case["case_id"]
            if not first and pace:
                await asyncio.sleep(pace)  # stay under the model's RPM limit
            first = False
            print(f"  · {case_id} round {round_no}/{runs} ...", flush=True)
            try:
                attempts_by_case[case_id].append(await _run_once(runner, case_id))
            except DailyQuotaExhausted as e:
                print(f"\n!! Daily request quota exhausted — stopping early.\n   {e}")
                incremental.write_text(json.dumps(snapshot(), indent=2, default=str), encoding="utf-8")
                return snapshot()
            incremental.write_text(json.dumps(snapshot(), indent=2, default=str), encoding="utf-8")

    return snapshot()


def _print_report(results: list[dict], runs: int) -> None:
    print("\n" + "=" * 78)
    print(f"RESULTS  ({runs} run(s) per case)")
    print("=" * 78)
    group_passes = 0
    for r in results:
        ok = "PASS" if r["group_pass"] else "FAIL"
        consist = "stable" if r["group_consistent"] else "VARIED"
        group_passes += int(r["group_pass"])
        print(f"\n[{ok}] {r['case_id']}  ({consist})")
        print(f"   expected group : {r['expected_group']}  | action {r['expected_action']}")
        print(f"   majority group : {r['majority_group']}  | action {r['majority_action']}")
        for i, a in enumerate(r["attempts"], 1):
            print(f"     run {i}: group={a['assigned_group']!r} action={a['action']!r} "
                  f"priority={a['priority']!r} confidence={a['confidence']!r}")
        if not r["group_consistent"] or not r["action_consistent"]:
            print("   ! INCONSISTENCY: outputs varied across runs (see above).")

    print("\n" + "-" * 78)
    print(f"Group accuracy (majority vote): {group_passes}/{len(results)}")
    varied = [r["case_id"] for r in results if not (r["group_consistent"] and r["action_consistent"])]
    print(f"Cases with run-to-run inconsistency: {varied or 'none'}")
    print("-" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the assignment-group pipeline.")
    parser.add_argument("--runs", type=int, default=3, help="runs per case (default 3)")
    parser.add_argument("--case", type=str, default=None, help="only this case_id")
    parser.add_argument("--pace", type=float, default=8.0,
                        help="seconds to wait between runs to respect RPM limits (default 8)")
    args = parser.parse_args()

    cases = _load_expected()
    if args.case:
        cases = [c for c in cases if c["case_id"].upper() == args.case.upper()]
        if not cases:
            raise SystemExit(f"No expected entry for case {args.case}")

    print(f"Running pipeline for {len(cases)} case(s), {args.runs} run(s) each...\n")
    results = asyncio.run(_evaluate(cases, args.runs, args.pace))
    _print_report(results, args.runs)

    out = _EVAL_DIR / "last_run.json"
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"\nFull transcript of outcomes written to {out}")


if __name__ == "__main__":
    main()
