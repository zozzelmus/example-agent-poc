"""Deterministic tools for the Assignment Group Evaluation pipeline.

Plain functions exposed to the agents as ADK FunctionTools. They do the work that
should NOT be left to an LLM: read the case record, load note attachments, fetch
the group catalog from a source of truth, mask PII, cross-check related parties,
look up prior cases, and validate that a chosen group exists.

Each tool reads/writes shared session state via `tool_context.state` so the
downstream agents can consume the verbatim structured results. The same functions
are called directly (with a CallbackContext) by the deterministic intake step in
agent.py — they only ever touch `.state`, so either context works.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from google.adk.tools.tool_context import ToolContext

# ---------------------------------------------------------------------------
# Paths / shared helpers
# ---------------------------------------------------------------------------

_PKG_ROOT = Path(__file__).resolve().parent
_CASES_DIR = _PKG_ROOT / "example_cases"
_DATA_DIR = _PKG_ROOT / "data"

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _case_dir(case_id: str) -> Path:
    return _CASES_DIR / case_id.strip().upper()


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

def load_case(case_id: str, tool_context: ToolContext) -> dict:
    """Load a case snapshot (parties, addresses, intake statement, summary).

    Args:
        case_id: The case identifier, e.g. "CASE-1002".
    """
    snapshot_path = _case_dir(case_id) / "snapshot.json"
    if not snapshot_path.exists():
        return {"error": f"No snapshot found for case_id '{case_id}' at {snapshot_path}"}
    case = _read_json(snapshot_path)
    tool_context.state["case_id"] = case.get("case_id", case_id)
    tool_context.state["case"] = case
    return case


def load_notes(case_id: str, tool_context: ToolContext) -> dict:
    """Load the .txt note attachments referenced by a case snapshot.

    Args:
        case_id: The case identifier, e.g. "CASE-1002".
    """
    case = tool_context.state.get("case")
    if not case or case.get("case_id", "").upper() != case_id.strip().upper():
        case = load_case(case_id, tool_context)
        if "error" in case:
            return case

    base = _case_dir(case_id)
    notes: list[dict] = []
    for rel in case.get("attachments", []):
        note_path = base / rel
        if note_path.exists():
            notes.append({"file": rel, "text": note_path.read_text(encoding="utf-8")})
        else:
            notes.append({"file": rel, "text": "", "error": "attachment not found"})

    result = {
        "count": len(notes),
        "notes": notes,
        "combined_text": "\n\n".join(n.get("text", "") for n in notes),
    }
    tool_context.state["notes"] = result
    return result


def retrieve_assignment_matrix(tool_context: ToolContext) -> dict:
    """Return the current assignment-group catalog and routing rules.

    The catalog lives in data/assignment_matrix.json so it can change without a
    prompt/redeploy. Use it as the ONLY valid set of groups to route to.
    """
    matrix = _read_json(_DATA_DIR / "assignment_matrix.json")
    tool_context.state["matrix"] = matrix
    return matrix


def redact_pii(case_id: str, tool_context: ToolContext) -> dict:
    """Mask direct identifiers (names, addresses, emails, phones) in the case.

    Args:
        case_id: The case identifier, e.g. "CASE-1002".
    """
    case = tool_context.state.get("case") or load_case(case_id, tool_context)
    if "error" in case:
        return case
    notes = tool_context.state.get("notes") or load_notes(case_id, tool_context)

    pii_map: dict[str, str] = {}
    counters = {"PERSON": 0, "ADDRESS": 0}

    def token_for(value: str, kind: str) -> str:
        value = (value or "").strip()
        if not value or value.lower() in ("unknown", "withheld", "anonymous"):
            return value or f"[{kind}]"
        for tok, original in pii_map.items():
            if original == value:
                return tok
        counters[kind] += 1
        tok = f"[{kind}_{counters[kind]}]"
        pii_map[tok] = value
        return tok

    redacted_parties = []
    for party in case.get("involved_parties", []):
        redacted_parties.append({
            "role": party.get("role"),
            "name": token_for(party.get("name", ""), "PERSON"),
            "title": party.get("title"),
            "address": token_for(party.get("address", ""), "ADDRESS"),
        })

    def scrub(text: str) -> str:
        if not text:
            return text
        for tok, original in pii_map.items():
            if original:
                text = text.replace(original, tok)
        text = _EMAIL_RE.sub("[EMAIL]", text)
        text = _PHONE_RE.sub("[PHONE]", text)
        return text

    redacted_case = {
        "case_id": case.get("case_id"),
        "intake_date": case.get("intake_date"),
        "intake_channel": case.get("intake_channel"),
        "case_summary": scrub(case.get("case_summary", "")),
        "intake_statement": scrub(case.get("intake_statement", "")),
        "involved_parties": redacted_parties,
    }
    redacted_notes = scrub(notes.get("combined_text", ""))

    tool_context.state["pii_map"] = pii_map
    tool_context.state["redacted_case"] = redacted_case
    tool_context.state["redacted_notes"] = redacted_notes
    return {
        "redacted_case": redacted_case,
        "redacted_notes": redacted_notes,
        "pii_tokens": list(pii_map.keys()),
    }


def resolve_related_parties(case_id: str, tool_context: ToolContext) -> dict:
    """Cross-check involved parties for shared addresses / linked identities.

    Args:
        case_id: The case identifier, e.g. "CASE-1002".
    """
    case = tool_context.state.get("case") or load_case(case_id, tool_context)
    if "error" in case:
        return case

    parties = case.get("involved_parties", [])
    findings: list[dict] = []
    for i in range(len(parties)):
        for j in range(i + 1, len(parties)):
            a, b = parties[i], parties[j]
            addr_a, addr_b = _norm(a.get("address", "")), _norm(b.get("address", ""))
            if addr_a and addr_a not in ("withheld", "unknown") and addr_a == addr_b:
                findings.append({
                    "type": "shared_address",
                    "parties": [a.get("name"), b.get("name")],
                    "roles": [a.get("role"), b.get("role")],
                    "detail": f"{a.get('name')} and {b.get('name')} share address '{a.get('address')}'.",
                    "severity_hint": "Possible undisclosed conflict of interest.",
                })

    result = {"conflict_count": len(findings), "findings": findings}
    tool_context.state["coi_findings"] = result
    return result


def lookup_open_cases(case_id: str, tool_context: ToolContext) -> dict:
    """Search the case registry for prior/open cases involving the same parties.

    Args:
        case_id: The case identifier, e.g. "CASE-1002".
    """
    case = tool_context.state.get("case") or load_case(case_id, tool_context)
    if "error" in case:
        return case

    registry = _read_json(_DATA_DIR / "case_registry.json").get("cases", [])
    incoming = case.get("involved_parties", [])
    incoming_names = {_norm(p.get("name", "")) for p in incoming if _norm(p.get("name", ""))}
    incoming_addrs = {_norm(p.get("address", "")) for p in incoming
                      if _norm(p.get("address", "")) not in ("", "withheld", "unknown")}

    matches: list[dict] = []
    for record in registry:
        if record.get("case_id") == case.get("case_id"):
            continue
        reasons = []
        for rp in record.get("parties", []):
            if _norm(rp.get("name", "")) in incoming_names:
                reasons.append(f"name match: {rp.get('name')}")
            if _norm(rp.get("address", "")) in incoming_addrs:
                reasons.append(f"address match: {rp.get('address')}")
        if reasons:
            matches.append({
                "case_id": record.get("case_id"),
                "status": record.get("status"),
                "group": record.get("group"),
                "summary": record.get("summary"),
                "match_reasons": sorted(set(reasons)),
            })

    result = {"match_count": len(matches), "related_cases": matches}
    tool_context.state["related_cases"] = result
    return result


def validate_routing(group_name: str, tool_context: ToolContext) -> dict:
    """Validate that a proposed assignment group exists in the catalog.

    Args:
        group_name: The group name to validate, e.g. "Workplace Safety & Violence".
    """
    matrix = tool_context.state.get("matrix") or retrieve_assignment_matrix(tool_context)
    valid_names = [g["name"] for g in matrix.get("groups", [])]
    target = (group_name or "").strip()
    if target in valid_names:
        return {"valid": True, "group_name": target}
    lowered = {n.lower(): n for n in valid_names}
    return {
        "valid": False,
        "group_name": target,
        "suggestion": lowered.get(target.lower()),
        "allowed_groups": valid_names,
        "reason": "Group name is not in the source-of-truth catalog.",
    }
