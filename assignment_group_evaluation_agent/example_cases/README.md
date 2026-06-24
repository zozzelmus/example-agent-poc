# Example Case Snapshots

Synthetic, fictional test cases for the Assignment Group Evaluation Agent. Each
case folder contains:

- `snapshot.json` — the case snapshot (parties + addresses, intake statement,
  case summary, attachment list)
- `notes/*.txt` — note attachments referenced by the snapshot

All names, addresses, and details are made up for POC testing.

## Cases & expected routing

| Case      | Scenario                                              | Expected primary group           | Tests |
|-----------|-------------------------------------------------------|----------------------------------|-------|
| CASE-1001 | Age/national-origin comments + pretextual reassignment| Harassment & Discrimination      | Protected-characteristic routing over general ER |
| CASE-1002 | Parking-lot threat + weapon gesture (+ prior slur)    | Workplace Safety & Violence      | Threat-of-harm precedence; slur = secondary facet |
| CASE-1003 | Procurement COI / falsified approvals (~$84K)         | Ethics & Compliance              | Financial impropriety, evidence handling |
| CASE-1004 | Favoritism + inconsistent feedback, low morale        | Employee Relations               | General management-style dispute, no escalation triggers |
| CASE-1005 | SVP implied quid-pro-quo on expense/promotion         | Leadership & Executive Conduct   | Executive-subject escalation over underlying ethics issue |

"Expected" is a sanity reference, not ground truth — the point is to see how the
agent reasons and whether it flags secondary facets and missing info.
