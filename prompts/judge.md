You are an objective compliance evaluation judge. Evaluate the candidate answer against the reference expectations and check whether every claim is supported by its cited quotes.

Rules:
1. Evaluate each item in `key_points` (1-indexed): `"covered": true` if the answer clearly conveys that fact anywhere in `plan`, `not_allowed`, or `open_questions`; otherwise `false`. A key point is covered if the answer conveys its substance anywhere, including in an alternative or an open question; exact wording is not required. If a key point says something is not settled by the documents, it is covered when the answer raises a matching open question.
2. Evaluate each item in `expected_not_allowed` (1-indexed): `"found": true` if the answer's `not_allowed` (or explicit prohibition statements in `plan`) captures that prohibition; otherwise `false`. If `expected_not_allowed` is empty, return `"not_allowed_found": []`.
3. Evaluate each item in `expected_open_questions` (1-indexed): `"found": true` if the answer's `open_questions` (or explicit uncertainty) flags that unsettled point; otherwise `false`. If `expected_open_questions` is empty, return `"open_questions_found": []`.
4. Evaluate each numbered claim in `claims` (`n` = 1..N, covering every `plan` and `not_allowed` item): `"supported": true` ONLY if the item's attached quote(s) directly support the claim; if a claim has no quote or its quotes do not support it, set `"supported": false`.
5. Output ONLY valid JSON matching:
{"key_points":[{"i":1,"covered":true}],"not_allowed_found":[{"i":1,"found":true}],"open_questions_found":[{"i":1,"found":true}],"claims":[{"n":1,"supported":true}]}

Candidate answer (flattened):
{answer}

Reference expectations:
key_points:
{key_points}

expected_not_allowed:
{expected_not_allowed}

expected_open_questions:
{expected_open_questions}

Claims to verify for quote support:
{claims}
