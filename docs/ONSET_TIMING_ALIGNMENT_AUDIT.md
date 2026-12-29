# Onset timing and annotation alignment audit

2026-12-01. This read-only investigation used the frozen 64-recording experiment head, its 64 TRAIN-fit recordings, and the same eight TRAIN-dev recordings. No labels, model weights, thresholds, or production behavior were changed. No official VALID/TEST data was accessed.

## Findings

The early development predictions are concentrated in one recording, not a universal model delay. Among repeated boundaries matched at the correct pitch within 100 ms:

| Signed prediction minus annotation offset | TRAIN-fit | TRAIN-dev |
| --- | ---: | ---: |
| Matched boundaries | 102 | 13 |
| Median | 0.0 ms | -58.6 ms |
| Interquartile range | -11.0 to +8.4 ms | -69.5 to -48.1 ms |
| More than 30 ms early | 14 | 11 |
| More than 30 ms late | 11 | 0 |

Negative means early. These distributions are conditional on matching within 100 ms; unmatched events are not included, so they do not describe all prediction errors. Matching is deterministic one-to-one maximum-cardinality matching, not minimum-error matching.

Ten of the eleven early development matches come from `F01_0295_0002_2_D`, which contains 12 of the 24 repeated reference boundaries. Its matched model offsets have a median of -60.5 ms and range from -86.7 to -31.9 ms. Its acoustic peak offsets have a median of -22.3 ms. Another recording, `F01_0364_0002_2`, has two model matches at -10 ms but acoustic offsets around +32 ms. A single recording therefore dominates the aggregate relaxed-tolerance gain, and the direction/magnitude is not uniform across recordings.

## Frame timestamps matter, but do not justify a global patch

Feature extraction and RMS alignment use 1,024-sample windows at 16 kHz, `center=False`, and a 10 ms hop. The physical window center is 32 ms after its left-edge timestamp. Targets and decoded events use the frame grid; the acoustic-flux proxy in this audit uses window-center timestamps. Alignment currently indexes RMS activity at the left edge without adding 32 ms. This creates a timing convention that must be explicit when comparing predictions, labels, and acoustic peaks.

For repeated events with both model and acoustic matches, the median model-minus-acoustic offset is -32 ms on fit data and -42 ms on development data. This is consistent with a substantial frame-convention contribution, but is not proof that every onset should move by 32 ms: a spectral window integrates audio over time, and its peak is not verified attack ground truth.

Diagnostic shifts of predicted timestamps gave:

| Prediction shift | Fit repeated matches, 30 ms | Dev repeated matches, 30 ms |
| --- | ---: | ---: |
| None | 77/215 | 2/24 |
| -32 ms | 38/215 | 0/24 |
| +32 ms | 36/215 | 7/24 |

The +32 ms shift helps this development sample but sharply hurts fit-label agreement. A correction selected from the median fit repeated-match error is zero. No shift was selected using development performance, and none was applied. These checks shift complete decoded timelines for diagnosis; they do not simulate retraining with a corrected frame convention.

## Alignment evidence and limitations

The current alignment maximizes correlation between binary reference voiced activity and thresholded RMS activity over one global shift in [-750, +750] ms. This supports broad audio/MIDI alignment but provides little or no information about internal attacks when adjacent notes remain voiced. The preparation code marks a result usable whenever correlation is available; it does not require a strong score, an interior optimum, or per-onset acoustic agreement.

Thirteen of the 64 fit recordings and one of the eight development recordings hit the shift-search limit. The development case is `M02_0048_0001_1_D`, at +750 ms. These are uncertainty flags, not proof of incorrect labels. The dominant early-error recording is not at the limit: its shift is +210 ms and activity correlation is about 0.479.

Acoustic evidence was measured independently of the model as positive log-mel-change peaks above median plus twice median absolute deviation, separated by at least 30 ms. One-to-one matches within 30 ms yielded:

| Reference timeline | Fit repeated acoustic matches | Dev repeated acoustic matches |
| --- | ---: | ---: |
| Raw, without saved alignment shift | 77/215 | 3/24 |
| Current aligned labels | 84/215 | 14/24 |
| Current aligned labels plus 32 ms | 103/215 | 6/24 |

Existing alignment improves aggregate acoustic agreement over raw timestamps, particularly on development data. Shifting all labels by +32 ms helps fit but hurts development repeated-boundary agreement. Acoustic flux is a proxy, may detect unrelated spectral changes, and does not establish annotation correctness. The evidence supports neither removing alignment nor blindly shifting every label.

## Decision and next work

Do not scale training or globally shift predictions/labels based on this sample. The concrete issues to address are explicit frame-time conventions and alignment confidence, with recording-level diagnostics rather than a single aggregate score.

A suitable next implementation is an automated alignment-quality audit that records search-boundary hits, correlation quality and ambiguity, and local acoustic support for repeated attacks. Any label-adjustment or exclusion policy should be developed on TRAIN-fit only, preserve original annotations and provenance, and be tested against an unchanged development reference. A broader predeclared development sample would also reduce the influence of the single recording containing half the repeated boundaries. No such policy or relabeling was implemented in this audit.

## Reproduction

`data/local-tests/timing-alignment-v1/` contains scripts, per-recording alignment metadata, per-event offsets, diagnostic-shift results, and SHA-256 provenance. Run `python /audit/run.py` in `myproducer-poc:hum-song-pyin` with networking disabled and `PYTHONPATH=/app`; mount `backend` read-only at `/app`, `diverse-onset-v1` read-only at `/experiment`, the learned `train_alignment` directory read-only at `/align`, and a copy of this artifact directory writable at `/audit`. All source labels and weights stay read-only.
