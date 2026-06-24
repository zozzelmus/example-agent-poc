"""Assignment Group Evaluation agent — single-file implementation.

`root_agent` is a multi-agent pipeline that routes a conduct/HR snapshot case to
the correct assignment group:

    [intake: deterministic]  -> triage (LLM) -> routing (LLM)
        -> verification (LLM) -> disposition (deterministic)

Judgement lives in the LLM; mechanics live in code:
- Intake (load case/notes/matrix, redact PII, resolve parties, dup lookup) is
  deterministic — cheaper, reproducible, no model calls.
- triage / routing / verification need judgement -> LLM agents.
- The confidence gate / disposition is pure rules (verifier disagreed? P1?
  executive subject? COI flag? invalid group? -> human review), so it runs in
  code: perfectly consistent final records, and it folds in the output validator
  so a hallucinated group can never be auto-assigned.

Each run is 3 LLM calls. `SINGLE_AGENT` / `INSTRUCTION` at the bottom is the
original one-shot POC prompt, kept as a reference baseline.

Tools (load_case, load_notes, retrieve_assignment_matrix, redact_pii,
resolve_related_parties, lookup_open_cases, validate_routing) are defined here as
plain functions; the LLM agents take the ones they need as ADK FunctionTools.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from google.adk.agents.context import Context
from google.adk.agents.llm_agent import Agent
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.workflow import FunctionNode, JoinNode, Workflow

from .tools import (
    load_case,
    load_notes,
    lookup_open_cases,
    redact_pii,
    resolve_related_parties,
    retrieve_assignment_matrix,
)

# Model selection: a mid-range default, sized to each agent's necessity.
# - triage: simple severity bucketing -> a lighter model is enough.
# - routing / verification: the consequential judgement + adversarial check ->
#   the mid-range model.
# Set GEMINI_MODEL to force ALL agents onto one model (used by the eval harness);
# otherwise set TRIAGE_MODEL / ROUTING_MODEL / VERIFICATION_MODEL individually.
_GLOBAL_MODEL = os.environ.get("GEMINI_MODEL")  # optional global override


def _model(env_key: str, default: str) -> str:
    return _GLOBAL_MODEL or os.environ.get(env_key, default)


_MID_RANGE = "gemini-2.5-flash"
_LIGHT = "gemini-2.5-flash-lite"

TRIAGE_MODEL = _model("TRIAGE_MODEL", _LIGHT)
ROUTING_MODEL = _model("ROUTING_MODEL", _MID_RANGE)
VERIFICATION_MODEL = _model("VERIFICATION_MODEL", _MID_RANGE)

_CASE_RE = re.compile(r"CASE[-_ ]?(\d+)", re.IGNORECASE)
_CONF_ORDER = {"low": 0, "medium": 1, "high": 2}


# ===========================================================================
# Intake — deterministic workflow node (START of the graph)
# ===========================================================================

def intake_node(node_input: str, ctx: Context) -> str:
    """Deterministic intake: build the PII-safe case packet into session state.

    `node_input` is the user's request text (from the START node); the tools
    write the case packet into the shared `ctx.state` that the downstream agents
    read via their instruction providers.
    """
    if ctx.state.get("redacted_case"):
        return "Case packet already loaded."  # idempotent

    match = _CASE_RE.search(node_input or "")
    if not match:
        return "No case id found. Provide one, e.g. 'Route CASE-1002'."

    case_id = f"CASE-{match.group(1)}"
    case = load_case(case_id, ctx)
    if "error" in case:
        return case["error"]

    load_notes(case_id, ctx)
    retrieve_assignment_matrix(ctx)
    redact_pii(case_id, ctx)
    resolve_related_parties(case_id, ctx)
    lookup_open_cases(case_id, ctx)
    return f"Intake complete for {case_id}."


# ===========================================================================
# Instruction providers (inject verbatim state into the judgement agents)
# ===========================================================================

def _state_block(state: Any, keys: list[str]) -> str:
    """Render selected state keys as a labeled JSON context block."""
    lines = []
    for key in keys:
        value = state.get(key)
        if value is None:
            continue
        lines.append(f"### {key}\n{json.dumps(value, indent=2, default=str)}")
    return "\n\n".join(lines) if lines else "(no context loaded yet)"


def triage_instruction(ctx: ReadonlyContext) -> str:
    context = _state_block(ctx.state, ["redacted_case", "redacted_notes", "coi_findings", "related_cases"])
    return f"""\
You are the Severity Triage step. Assign an urgency/priority to the case,
independent of which group will own it.

Priority scale:
- P1 (Critical): credible threat of harm, weapons, violence, imminent safety risk.
- P2 (High): protected-class harassment/discrimination, retaliation, executive
  subject, fraud/financial impropriety with active exposure.
- P3 (Medium): policy violations, conflicts of interest without ongoing harm.
- P4 (Low): interpersonal/management-style disputes, morale issues.

Consider conflict-of-interest flags and related prior cases as aggravating.

CASE CONTEXT (redacted):
{context}

Respond with STRICT JSON only, no prose:
{{"priority": "P1|P2|P3|P4", "rationale": "<=2 sentences", "aggravating_factors": ["..."]}}
"""


def routing_instruction(ctx: ReadonlyContext) -> str:
    # Note: routing does NOT read `severity`. Which group (issue type) is
    # orthogonal to how urgent (P1-P4), so routing runs in parallel with triage.
    context = _state_block(ctx.state, ["redacted_case", "redacted_notes", "matrix", "coi_findings", "related_cases"])
    return f"""\
You are the Routing step. Choose exactly ONE primary assignment group for this
case from the catalog in `matrix` below. You may ONLY use a group name that
appears verbatim in the catalog — a downstream validator rejects anything else.

Apply the routing_rules in the matrix. Key tie-breakers:
- Protected-characteristic treatment -> Harassment & Discrimination.
- Any credible threat of harm -> Workplace Safety & Violence first.
- Senior leader/executive subject -> Leadership & Executive Conduct (note the
  underlying issue type).
When a case has multiple facets, pick the highest-severity/most-regulated one as
primary and record the rest as secondary facets.

CASE CONTEXT:
{context}

Respond with STRICT JSON only, no prose:
{{"recommended_group": "<exact catalog name>", "confidence": "High|Medium|Low",
  "rationale": "<=3 sentences", "secondary_facets": ["..."],
  "runner_up_group": "<name or null>", "missing_info": ["..."]}}
"""


def verification_instruction(ctx: ReadonlyContext) -> str:
    context = _state_block(ctx.state, ["redacted_case", "redacted_notes", "matrix", "routing", "coi_findings"])
    return f"""\
You are the Verification step: an independent reviewer. Do NOT defer to the
routing decision. Critically test it:
- Does the proposed group's summary actually fit the PRIMARY issue?
- Was a tie-breaker mis-applied (e.g. an unflagged protected-class facet, or a
  missed threat-of-harm, or an executive subject that should escalate)?
- Is the confidence justified by the evidence?

CASE CONTEXT (including the proposed `routing`):
{context}

Respond with STRICT JSON only, no prose:
{{"agree": true|false, "challenged_group": "<name or null>",
  "reason": "<=3 sentences", "recommended_confidence": "High|Medium|Low"}}
"""


# ===========================================================================
# LLM judgement agents
# ===========================================================================

triage_agent = Agent(
    model=TRIAGE_MODEL,
    name="triage_agent",
    description="Assigns case severity/priority (P1-P4) independent of the owning group.",
    instruction=triage_instruction,
    output_key="severity",
)

routing_agent = Agent(
    model=ROUTING_MODEL,
    name="routing_agent",
    description="Selects the single primary assignment group from the catalog.",
    instruction=routing_instruction,
    output_key="routing",
)

verification_agent = Agent(
    model=VERIFICATION_MODEL,
    name="verification_agent",
    description="Independent second opinion that can challenge the routing decision.",
    instruction=verification_instruction,
    output_key="verification",
)


# ===========================================================================
# Disposition — deterministic confidence gate + output validator
# ===========================================================================

def _parse_json(value: Any) -> dict:
    """Best-effort parse of an agent's JSON output (dict or fenced/raw string)."""
    if isinstance(value, dict):
        return value
    if not value:
        return {}
    for blob in reversed(re.findall(r"\{.*\}", str(value), re.DOTALL)):
        try:
            return json.loads(blob)
        except json.JSONDecodeError:
            continue
    return {}


def _compute_disposition(state: Any) -> dict:
    """Apply the confidence gate to the upstream reasoning — pure function."""
    routing = _parse_json(state.get("routing"))
    verification = _parse_json(state.get("verification"))
    severity = _parse_json(state.get("severity"))
    matrix = state.get("matrix") or {}
    coi = state.get("coi_findings") or {}
    related = state.get("related_cases") or {}
    redacted_case = state.get("redacted_case") or {}

    valid_names = [g["name"] for g in matrix.get("groups", [])]
    route_group = routing.get("recommended_group")
    disagreed = verification.get("agree") is False
    challenged = verification.get("challenged_group")

    final_group = challenged if (disagreed and challenged in valid_names) else route_group
    group_valid = final_group in valid_names

    confs = [routing.get("confidence"), verification.get("recommended_confidence")]
    ranked = [c for c in confs if isinstance(c, str) and c.lower() in _CONF_ORDER]
    final_conf = (min(ranked, key=lambda c: _CONF_ORDER[c.lower()]).capitalize()
                  if ranked else (routing.get("confidence") or "Low"))

    priority = severity.get("priority")

    reasons: list[str] = []
    if not group_valid:
        reasons.append(f"Proposed group '{final_group}' is not in the catalog.")
    if disagreed:
        reasons.append("Independent verification disagreed with the routing.")
    if isinstance(final_conf, str) and final_conf.lower() == "low":
        reasons.append("Effective confidence is Low.")
    if priority == "P1":
        reasons.append("Priority P1 (critical) requires human review.")
    if final_group == "Leadership & Executive Conduct":
        reasons.append("Executive/board sensitivity requires escalated handling.")
    if coi.get("conflict_count", 0) > 0:
        reasons.append("Unresolved conflict-of-interest flag(s).")

    return {
        "case_id": redacted_case.get("case_id") or state.get("case_id"),
        "action": "HUMAN_QUEUE" if reasons else "AUTO_ASSIGN",
        "assigned_group": final_group,
        "group_valid": group_valid,
        "priority": priority,
        "confidence": final_conf,
        "secondary_facets": routing.get("secondary_facets", []),
        "related_cases": [c.get("case_id") for c in related.get("related_cases", [])],
        "rationale": routing.get("rationale"),
        "human_review_reasons": reasons,
        "verifier_agreed": not disagreed,
    }


def disposition_node(ctx: Context) -> str:
    """Deterministic final step: confidence gate + validator -> auditable record.

    Reads the upstream reasoning from the shared `ctx.state`, writes the final
    record back to `state['disposition']`, and returns it as the terminal output.
    """
    text = json.dumps(_compute_disposition(ctx.state), indent=2)
    ctx.state["disposition"] = text
    return text


# ===========================================================================
# The pipeline (graph workflow). LlmAgents are graph nodes directly; the two
# deterministic steps are FunctionNodes; all nodes share ctx.state.
#
#   START → intake ─┬─→ triage ───────────────────┐
#                   └─→ routing → verification ────┴─→ join → disposition
#
# triage (severity) runs in PARALLEL with the routing → verification chain
# (group + adversarial check). `join` is an AND-barrier: disposition only fires
# once BOTH branches finish, so it sees severity, routing, and verification.
# The branches write disjoint state keys (severity / routing / verification), so
# the concurrent writes don't collide.
# ===========================================================================

intake = FunctionNode(func=intake_node, name="intake")
disposition = FunctionNode(func=disposition_node, name="disposition")
join = JoinNode(name="join")

root_agent = Workflow(
    name="assignment_group_pipeline",
    description="Routes a conduct/HR snapshot case to the correct assignment group.",
    edges=[
        ("START", intake),
        (intake, triage_agent, join),                       # branch A: severity
        (intake, routing_agent, verification_agent, join),  # branch B: group + check
        (join, disposition),
    ],
)
