---
name: hum-evaluation
description: Use when evaluating Hum to Clean Melody quality, inspecting persisted recordings, comparing references with detected melodies, or interpreting Guided Validation and Batch Evaluation results.
---

# Hum Evaluation

Evaluate the current Hum to Clean Melody behavior with the repository's existing evaluator and persisted evidence.

## Workflow

1. Read `docs/POC_STATUS.md` and the relevant entries in `docs/EXPERIMENTS.md`.
2. Use persisted recordings and analyses whenever they answer the question. Request new audio only when category coverage or evidence is genuinely insufficient.
3. Establish the baseline from the active Normal Mode configuration, not a remembered or manually reconstructed configuration.
4. Use the existing Evaluation, Guided Validation, and Batch Evaluation services. Do not create a parallel scoring implementation.
5. Report Melody Match average and median, normalized pitch, interval, sequence, segmentation, duration, extra notes, missing notes, and substitutions.
6. Inspect per-category results and individual regressions, especially common musical patterns.
7. Keep full-dataset and conservative/usable-dataset results separate.
8. Classify obvious human-performance mismatches conservatively. Ambiguous recordings remain in the usable set.
9. Never hide or delete a low-scoring recording. Explain exclusions and preserve immutable artifacts.
10. Do not judge success from the average alone. Consider median, category minimums, failure concentration, note-count errors, regressions, and dataset coverage.

## Persisted Evidence

When needed, inspect:

- `data/evaluation-runs/<recording-id>/recording.json`
- `data/evaluation-runs/<recording-id>/analyses/<analysis-id>/analysis.json`
- `data/evaluation-runs/<recording-id>/evaluations/<evaluation-id>.json`
- `data/evaluation-runs/batch-experiments/<experiment-id>.json`
- `data/evaluation-runs/validation-sessions/<session-id>.json`

Use linked IDs from session and experiment artifacts rather than guessing which analysis or evaluation belongs to a result.

## Output

State the dataset snapshot, active configuration, full and conservative metrics, category findings, material regressions, and the next evidence-supported action. Update `docs/EXPERIMENTS.md` only for meaningful experiments.
