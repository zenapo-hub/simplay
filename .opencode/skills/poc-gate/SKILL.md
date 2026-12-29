---
name: poc-gate
description: Use when making a formal MyProducer POC PASS or FAIL decision, rerunning Guided Validation, or deciding whether work may progress to the next POC.
---

# POC Gate

Make disciplined phase decisions from persisted validation evidence.

## POC #1 Question

> When an ordinary user hums a recognizable melody reasonably clearly, does Play Clean Melody usually preserve the melody they intended?

Use the existing Guided Validation implementation and criteria as the primary gate. Do not alter thresholds, classifications, or dataset membership merely to pass.

## Decision Inputs

Inspect:

- full-dataset and conservative/usable-dataset results
- average and median Melody Match
- category coverage and category minimums
- likely cleaner failures and their root causes
- conservatively identified human-performance mismatches
- material per-recording and per-category regressions
- dataset size and confidence

POCs do not require production perfection, but common musical patterns with material cleaner failures block progression.

## POC #1 Criteria

Use the criteria implemented by Guided Validation:

- at least three recordings in every required category
- conservative average Melody Match at least 75%
- conservative median at least 80%
- every represented category average at least 70%
- at least 75% of conservative recordings score at least 70%
- likely cleaner failures no more than 20% of the conservative dataset

## Outcome

For PASS, update `docs/POC_STATUS.md` to `POC #1: PASS`, link the persisted validation session and batch experiment, and mark POC #2 as allowed. Do not start POC #2 unless it is explicitly in scope.

For FAIL, update `docs/POC_STATUS.md` with the current blocker, evidence, and next objective. Do not start POC #2.

Always state `POC #1 STATUS: PASS` or `POC #1 STATUS: FAIL` explicitly.
