# example-agent-poc

A small POC I built to learn Google's **ADK (Agent Development Kit)** by building
the same thing twice — once the naive way, once the "real" way — and measuring
the gap between them.

The task: read a messy employee-conduct / HR case (parties, addresses, a written
intake statement, a few note attachments) and route it to the correct
**assignment group** — Harassment & Discrimination, Workplace Safety & Violence,
Ethics & Compliance, and so on.

## What's in here

- **`single_agent_baseline/`** — the naive version. One LLM call, one prompt, no
  tools. Reads the case, names a group. The "v1" you'd knock out in an afternoon.
- **`assignment_group_evaluation_agent/`** — the same task done properly: a
  multi-agent pipeline that redacts PII first, runs severity triage *in parallel*
  with routing + an adversarial second-opinion check, then a deterministic
  confidence gate decides auto-assign vs. send-to-a-human. ~10 deliberate
  upgrades over the baseline. Has its own
  [README](assignment_group_evaluation_agent/README.md) with the full diagram.
- **`comparison/`** — an A/B harness that runs both on the same cases and prints a
  side-by-side: accuracy plus a capability matrix of what the baseline simply
  can't do.

The guiding idea: **judgement lives in the LLM, mechanics live in code.** Loading
files, masking PII, cross-checking records, validating the final group — all
deterministic. Only triage / routing / verification actually call a model. That's
cheaper, more reproducible, and means a hallucinated group can never slip through
to an auto-assignment.

## Running it

Needs your Gemini key as `GOOGLE_API_KEY` in a `.env` at the repo root (it's
gitignored — bring your own).

```bash
source .venv/bin/activate

# interactive UI
adk web        # pick assignment_group_pipeline, then say "Route CASE-1002"

# eval — scores every case; --runs N re-runs to surface non-determinism
python -m assignment_group_evaluation_agent.eval.run_eval --runs 3

# baseline vs. pipeline, side by side
python -m comparison.compare --runs 3
```

The example cases in `assignment_group_evaluation_agent/example_cases/` are
entirely fictional.

## What this trained

Things I picked up / practiced building this:

- **ADK graph workflows** — `Workflow` with `FunctionNode`s, a `JoinNode`
  AND-barrier, and parallel branches sharing `ctx.state` (triage runs concurrently
  with routing → verification, so wall-clock is the max of the two, not the sum).
- **Multi-agent design** — breaking one fuzzy prompt into focused triage / routing
  / verification agents, including an adversarial verifier explicitly told *not* to
  defer to the router.
- **Knowing what to keep away from the LLM** — pushing PII redaction, conflict-of-
  interest detection, duplicate-case lookup, group validation, and the final
  confidence gate into plain deterministic Python.
- **Right-sizing models** — a lighter model for simple severity bucketing, a mid
  model for the consequential routing call, with per-agent env overrides.
- **Eval + measurement** — a harness that runs the *real* pipeline, scores against
  expected results, and repeats N times to catch flakiness (it actually surfaced
  one inconsistent case that traced back to an ambiguous catalog entry).
- **Designing around real constraints** — pacing, retry, and resume around
  free-tier API quotas so a long eval sweep doesn't lose work to a 429.

> A learning POC, not production code — synthetic data, mid-range models, and a
> single dev API key.
