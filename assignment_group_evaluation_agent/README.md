# Assignment Group Evaluation Agent

A proof-of-concept conduct/HR pipeline that reads a **snapshot case** (parties,
addresses, intake statement, summary, and `.txt` note attachments) and routes it
to the correct **assignment group**.

It started as a single prompt (`SINGLE_AGENT` in `agent.py`) and grew into a
small multi-agent pipeline with deterministic tooling around it.

## Pipeline

Built as an ADK graph `Workflow` (the non-deprecated successor to
`SequentialAgent`). Nodes share `ctx.state`; the LlmAgents are graph nodes
directly and the two deterministic steps are `FunctionNode`s. The graph forks:
**triage runs in parallel with the routing → verification chain**, and a
`JoinNode` barrier reunites them before disposition.

```
user: "Route CASE-1002"
        │
       START
        ▼
[intake]  FunctionNode — DETERMINISTIC (no LLM)
        load_case → load_notes → retrieve_assignment_matrix
        → redact_pii → resolve_related_parties → lookup_open_cases
        │   (writes a PII-safe "case packet" into ctx.state)
        ├─────────────────────────────┐
        ▼                             ▼
[triage_agent]  LLM           [routing_agent]  LLM → picks ONE group
  severity P1–P4                      ▼
  (group-independent)         [verification_agent]  LLM → independent
        │                       second opinion; may challenge routing
        │                             │
        └─────────► [join] ◄──────────┘   AND-barrier: waits for BOTH
                      ▼
[disposition]  FunctionNode — DETERMINISTIC → validates the group, applies the
               confidence gate → AUTO_ASSIGN or HUMAN_QUEUE, final record
```

Why this is safe: triage (severity = *how urgent*) and routing (*which group*)
are orthogonal, so routing does not read `severity`. The two branches write
disjoint state keys (`severity` vs `routing`/`verification`), so the concurrent
writes never collide. Still 3 LLM calls per case — but wall-clock is now
`max(triage, routing+verification)` instead of the sum.

Judgement lives in the LLM; mechanics live in code:
- **Intake** (load files, redact PII, cross-check records) is deterministic —
  cheaper, reproducible, and removes ~6 model calls per run.
- **triage / routing / verification** genuinely need judgement → LLM agents.
- **Disposition** is a pure rule set (verifier disagreed? P1? executive subject?
  COI flag? invalid group? → human review). Running it in code makes the final
  record perfectly consistent for the same upstream reasoning, folds in the
  output validator (#9), and saves a model call. Each run is **3 LLM calls**.

## The 10 improvements (all implemented)

Tools (`tools.py`):
1. **`load_notes`** — reads the `.txt` attachments the snapshot references.
2. **`retrieve_assignment_matrix`** — RAG over `data/assignment_matrix.json`, the
   source-of-truth catalog (edit it without touching prompts).
3. **`redact_pii`** — masks names/addresses/emails/phones; keeps a `pii_map`.
4. **`resolve_related_parties`** — flags shared-address conflicts of interest.
5. **`lookup_open_cases`** — matches parties against `data/case_registry.json`.
9. **`validate_routing`** — confirms the chosen group is in the catalog; the
   disposition step applies this deterministically so a hallucinated group can
   never be auto-assigned.
   (`load_case` is the snapshot loader the others build on.)

Agents (`agent.py`):
6. **Severity triage agent** — separates urgency from ownership.
7. **Verification agent** — adversarial second opinion.
8. **Disposition / confidence gate** — human-in-the-loop handoff.

Eval (`eval/`):
10. **Eval harness** — runs the real pipeline per case, scores against
    `eval/expected.json`, and supports `--runs N` to surface non-determinism.

## Running it

The API key lives in a single `.env` at the **repo root** (shared by both agent
projects). `adk` finds it by walking up from the agent dir, and the eval harness
loads it automatically — so no manual `source`/`export` is needed.

```bash
# from the repo root
source .venv/bin/activate

# interactive
adk web                       # then pick assignment_group_pipeline, say "Route CASE-1002"

# evaluation — every case, 3 runs each, compared for consistency
python -m assignment_group_evaluation_agent.eval.run_eval --runs 3
python -m assignment_group_evaluation_agent.eval.run_eval --case CASE-1002 --runs 3
```

### Models — mid-range, sized per agent

Each agent uses a model matched to its necessity (deterministic steps use none):

| step          | model (default)          | why                                  |
|---------------|--------------------------|--------------------------------------|
| intake        | — (deterministic)        | pure data prep                       |
| triage        | `gemini-2.5-flash-lite`  | simple severity bucketing            |
| routing       | `gemini-2.5-flash` (mid) | the consequential judgement          |
| verification  | `gemini-2.5-flash` (mid) | independent adversarial check        |
| disposition   | — (deterministic)        | mechanical confidence gate           |

Override per step with `TRIAGE_MODEL` / `ROUTING_MODEL` / `VERIFICATION_MODEL`,
or set `GEMINI_MODEL` to force ALL agents onto one model (the eval harness does
this to run the whole sweep on a single budgeted model).

### Quota note

Observed free-tier limits on the dev key in `.env`:

| model                   | status on this key                       |
|-------------------------|------------------------------------------|
| `gemini-2.0-flash`      | unusable — daily limit **0**             |
| `gemini-2.5-flash-lite` | **20 requests/day** (exhausts fast)      |
| `gemini-2.5-flash`      | **5 requests/minute**, has daily budget  |
| `gemini-2.5-pro`        | input-token/day limit 0                  |

At 3 calls/run, 5 RPM means ~1 run/minute — so the harness paces runs
(`--pace 50`), retries per-minute 429s, **aborts cleanly on a per-day cap**, and
**saves `eval/last_run.json` after every run** so a mid-eval stop loses nothing.
A paid key removes the waiting.

## Test results (3 runs/case, gemini-3.1-flash-lite)

Full sweep of all 5 cases, 3 runs each (`eval/results.png`, `eval/results.txt`):

| Case | Expected group | Result (majority) | Action | 3-run consistency |
|------|----------------|-------------------|--------|-------------------|
| CASE-1001 | Harassment & Discrimination | ✅ match | AUTO_ASSIGN | stable 3/3 |
| CASE-1002 | Workplace Safety & Violence | ✅ match | HUMAN_QUEUE (P1) | stable 3/3 |
| CASE-1003 | Ethics & Compliance | ✅ match | HUMAN_QUEUE | **VARIED** (1× WIU) → fixed |
| CASE-1004 | Employee Relations | ✅ match | AUTO_ASSIGN | stable 3/3 |
| CASE-1005 | Leadership & Executive Conduct | ✅ match | HUMAN_QUEUE | stable 3/3 |

**5/5 correct on majority vote.** The harness flagged one inconsistency:
CASE-1003 routed to *Workplace Investigations Unit* on 1 of 3 runs (the model's
own rationale argued Ethics & Compliance but it emitted WIU). Root cause: the
catalog listed "conflicts of interest" and "falsification of records" under
**both** Ethics & Compliance and WIU. Fixed by disambiguating the WIU
definition + adding a tie-break rule (fraud/COI → Ethics & Compliance; WIU only
when no group clearly owns it). After the fix, CASE-1003 is stable 3/3 on Ethics
& Compliance (`eval/results_case1003_fixed.png`). Note the deterministic gate
still sent all three pre-fix runs to HUMAN_QUEUE, so the flip never caused an
unsafe auto-assignment.

Render a screenshot of the latest `eval/last_run.json`:
```bash
python -m assignment_group_evaluation_agent.eval.render_results eval/results.png
```

> Quota: the full 15-run sweep needs a model with daily budget. flash-lite (20/day),
> 2.5-flash, and flash-latest all hit their per-day caps during testing;
> `gemini-3.1-flash-lite` completed the full sweep. Use `GEMINI_MODEL` to pick one.

## Layout

```
assignment_group_evaluation_agent/
  agent.py                     # instructions + 4 agents + deterministic
                               # intake/disposition + root_agent + SINGLE_AGENT baseline
  tools.py                     # the 7 deterministic tools + shared helpers
  data/
    assignment_matrix.json     # source-of-truth group catalog
    case_registry.json         # mock prior/open cases for dup lookup
  example_cases/CASE-100X/      # snapshot.json + notes/*.txt  (see its README)
  eval/
    expected.json              # expected routing per case
    run_eval.py                # end-to-end scoring + consistency harness (round-robin, --runs N)
    render_results.py          # render last_run.json as a terminal-style PNG
    results.png / results.txt  # captured 5x3 sweep
    results_case1003_fixed.png # CASE-1003 stable after the matrix fix
```
