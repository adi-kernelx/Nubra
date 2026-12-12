# Example answers

Real `/v1/plan` answers for the three example scenarios (S01–S03), taken from the full evaluation run in [`reports/eval_all.json`](../reports/eval_all.json).

Each file holds the scenario, the draft and judge models, the judge's scores, and the complete answer with its citations (document, page, verbatim quote). Every quote passed the grounding check against the active corpus.

| File | Draft model | Quality | Plan items |
|---|---|---|---|
| [S01.json](S01.json) | openrouter-nemotron | 0.63 | 11 |
| [S02.json](S02.json) | gemini-3.6-flash | 0.30 | 6 |
| [S03.json](S03.json) | openrouter-nemotron | 0.87 | 8 |
