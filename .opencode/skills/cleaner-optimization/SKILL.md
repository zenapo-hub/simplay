---
name: cleaner-optimization
description: Use after diagnostics prove a Melody Cleaner failure and focused dataset-level parameter tuning or a small adaptive segmentation change must be evaluated and promoted safely.
---

# Cleaner Optimization

Optimize cleaner behavior against persisted raw analyses while protecting melody preservation and strong categories.

## Workflow

1. Read the promoted settings and cleaner version from code, environment fallbacks, and `docs/POC_STATUS.md`.
2. Use that exact Normal Mode configuration as baseline.
3. Reuse persisted raw analysis when extraction does not need to change.
4. Select only parameters implicated by `segmentation-diagnostics`.
5. Start with a small coarse search, then refine only promising ranges. Avoid combinatorial brute force and keep existing Batch Evaluation limits.
6. When static thresholds demonstrably conflict across musical patterns, test one small adaptive logic change at a time.
7. Add deterministic synthetic tests for the diagnosed behavior and nearby regressions before promotion.
8. Compare candidates across the complete conservative/usable dataset.
9. Measure average, median, per-category scores, extra notes, missing notes, substitutions, improved recordings, unchanged recordings, and regressions.
10. Inspect every material regression. Reject a candidate that improves one category while materially damaging another important category.
11. Prefer the smallest measurable improvement and avoid overfitting the current small dataset.
12. Revert candidates that fail dataset-level validation. Promote code and all canonical configuration fallbacks only when justified.

## Historical Context

An earlier promotion changed:

- `voiced_probability_threshold`: `0.65` to `0.60`
- `minimum_note_duration_seconds`: `0.12` to `0.165`

That reduced false extra notes. The higher minimum was later proven to discard legitimate Quick Steps notes, but a global reduction introduced false notes. Cleaner v2 therefore retained `0.165` and added evidence-supported adaptive short-note handling. Do not assume any historical hypothesis still applies; verify it against current persisted frames.

Acceptable targeted changes include onset-supported rapid transitions, confidence-plus-onset short-note acceptance, pitch hysteresis, drift consolidation, and preserving same-pitch notes when attack evidence exists. Implement only the mechanism supported by diagnostics.

Do not add a new pitch model unless pYIN is demonstrated to be the limiting stage.

## Promotion Record

Persist the decisive batch experiment, update `docs/EXPERIMENTS.md`, record durable rationale in `docs/DECISIONS.md`, and update `docs/POC_STATUS.md`. Do not log every temporary combination.
