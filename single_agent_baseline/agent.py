"""Single-agent baseline — the original one-shot POC router.

ONE LlmAgent, the original prompt, NO tools and NO pipeline. Given a case it
names an assignment group in a single LLM call. This is the A/B baseline for the
multi-step pipeline in ../assignment_group_evaluation_agent.

What it deliberately does NOT have (that the pipeline does):
- no PII redaction (it sees raw names/addresses),
- no deterministic conflict-of-interest / duplicate-case checks,
- no severity/priority,
- no independent verification,
- no auto-assign vs. human-review gate,
- no validation that the chosen group actually exists.

It just reads the case and emits a group + confidence.
"""

from __future__ import annotations

import os

from google.adk.agents.llm_agent import Agent

MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

INSTRUCTION = """\
You are the Assignment Group Evaluation Agent for an Employee Conduct & HR case
management system. Read the snapshot of a case and determine which single
assignment group should own it.

# Assignment Group Matrix
- Employee Relations: general workplace conflict, interpersonal disputes,
  performance-management disputes, policy violations, attendance/insubordination.
- Workplace Investigations Unit: formal investigations with no clear domain owner
  elsewhere, or retaliation claims.
- Harassment & Discrimination: protected characteristics — sexual harassment,
  discrimination, hostile work environment, EEO complaints.
- Workplace Safety & Violence: threats, physical altercations, weapons,
  intimidation, safety endangerment.
- Ethics & Compliance: fraud, bribery, theft, conflicts of interest, financial
  impropriety, regulatory/code-of-conduct breaches, whistleblower reports.
- Substance & Fitness for Duty: drug/alcohol use, impairment, fitness for duty.
- Data & Privacy Conduct: misuse of confidential data, privacy breaches,
  unauthorized access, data exfiltration.
- Leadership & Executive Conduct: subject is a senior leader/executive, or
  heightened reputational/board sensitivity.

# Routing guidance
- Choose the group that owns the PRIMARY issue; note any secondary facet.
- Protected characteristics -> Harassment & Discrimination.
- Credible threat of harm -> Workplace Safety & Violence first.
- Senior leader/executive subject -> Leadership & Executive Conduct.

Respond with STRICT JSON only, no prose:
{"recommended_group": "<exact group name>", "confidence": "High|Medium|Low",
 "rationale": "<=3 sentences"}
"""

root_agent = Agent(
    model=MODEL,
    name="single_agent_baseline",
    description="One-shot conduct/HR router (no tools, no pipeline).",
    instruction=INSTRUCTION,
)
