# Gold Labeling

The gold dataset and labeling harness are part of the project, not disposable competition scratch.

The final system was tuned against local labels because the final phase only allowed two public submissions. That made the labeling loop the highest-leverage component in the repo.

## Assets

- `data/processed/labels/warmup_gold_manifest.jsonl` — warm-up labels
- `.claude/skills/` — labeler, verifier, audit, and free-text evaluation skills
- `tools/manifest_viewer.py` — local browser UI for reviewing labels and copying audit prompts

Generated pages, raw PDFs, SQLite DBs, and audit artifacts are ignored because they can be rebuilt from the raw challenge data and API-backed pipeline.

Final-phase labels are intentionally not checked in. They contain final question answers and page references. Keep the public repo to warm-up labels unless publication is explicitly cleared.

## Skill Inventory

| Skill | Status | Role |
| --- | --- | --- |
| `labeler-det` | final-used | Draft deterministic gold rows for boolean, number, date, name, and names questions. |
| `labeler-ft` | final-used | Draft free-text gold rows with phrase-level grounding. |
| `verifier-grounding` | final-used | Audit cited pages for missing pages, unnecessary pages, and wrong-page errors. |
| `verifier-ft-quality` | final-used | Score free-text gold answers against the five judge criteria. |
| `audit-gold` | latest / final audit | End-to-end row audit after the split labeler/verifier loop. This is the newest skill and the cleanest final review path. |
| `eval-ft-answer` | warm-up tuning only | Score pipeline free-text answers against warm-up gold labels to improve prompts. It is not a final labeling skill. |

The old per-skill `evals/evals.json` calibration fixtures were deleted. They were useful during prompt development, but stale mini-fixtures are doc sprawl in a public repo. The durable explanation is the skill body plus this file.

## Workflow

The labeling system used separate roles:

1. `labeler-det` labels deterministic questions: boolean, number, date, name, names.
2. `labeler-ft` drafts grounded free-text answers.
3. `verifier-grounding` audits page citations and searches for missing proof pages.
4. `verifier-ft-quality` checks free-text answer quality and source alignment.
5. `audit-gold` and `eval-ft-answer` support broader manifest review.

The point was separation of incentives. The labeler tries to answer. The verifier tries to break the grounding. That caught missing pages, wrong-page citations, and overconfident labels.

The final phase used the split labeler/verifier workflow plus the later `audit-gold` pass. The modification timestamps also match that history: `eval-ft-answer` was created first for warm-up prompt tuning, the labeler/verifier skills were updated on March 21-22, and `audit-gold` is the newest skill.

## Publish Safety

The checked-in warm-up manifest contains question text, participant-created reference answers, doc IDs, page numbers, and short audit notes. It does not contain raw PDFs, page markdown, API keys, provider secrets, submission tokens, or generated SQLite/vector artifacts.

For public GitHub, the clean position is:

- keep final-phase labels out of the public repo unless the final dataset is officially public or the organizer has approved publication
- do not include raw documents, generated pages, full page text, audit artifacts, or platform credentials
- keep `.env.example`, never `.env`
- describe the labels as local evaluation data, not as official organizer ground truth

The competition site says the full private set, results, and winning approaches are released after the awards ceremony for reproducibility and community research. The Terms still restrict redistribution of non-public competition materials, so this repo holds back final-phase labels by default.

## Manifest Viewer

Run:

```bash
.venv/bin/python tools/manifest_viewer.py --phase warmup --port 8765
```

The viewer provides:

- searchable question list
- answer-type, bucket, status, and answerability filters
- rendered gold pages
- copy buttons for labeler/verifier prompts
- review status updates

It is a local audit tool, not part of the online RAG runtime.

## Why Keep This

This project did well because retrieval improvements were measured against a strong local eval set. The gold dataset and verifier skills are the evidence for that process.

The runtime answers questions. The labeling system explains how the runtime was made trustworthy.
