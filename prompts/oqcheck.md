You are verifying whether retrieved regulatory passages definitively answer previously open compliance questions.

Rules:
1. Read each question and ONLY the passages labelled for that question (`[Q1-P1]`, `[Q1-P2]`, ...).
2. Mark `"answered": true` ONLY if a passage for that question clearly and directly settles it without guessing.
3. If `"answered": true`, provide:
   - `"step"`: concise actionable compliance requirement answering the question
   - `"why"`: brief reason citing the document/rule
   - `"id"`: exact passage id (e.g. `"Q1-P2"`)
   - `"quote"`: exact verbatim substring of 30 words or fewer copied from that passage
4. If the passages do not settle the question, set `"answered": false` (and omit or leave empty step/why/id/quote).
5. Output ONLY valid JSON matching this schema:
{"results":[{"q":1,"answered":true,"step":"...","why":"...","id":"Q1-P2","quote":"<=30 words verbatim"}]}

Questions and passages:
{items}
