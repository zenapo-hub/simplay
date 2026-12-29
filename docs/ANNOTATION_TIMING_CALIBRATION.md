# Annotation-timing calibration before further decoder work

2026-12-01: decoder work was paused. This read-only experiment confirms that timing offsets can materially change apparent model errors, but the tested acoustic aligner is not reliable enough to correct real annotations automatically. No decoder, model weight, or source label was changed.

## Design and limits

Used all 171 screen-passed TRAIN-fit recordings and no development, official VALID, or TEST recordings. Applied known global annotation shifts of -120, -80, -40, +40, +80, and +120 ms, plus an unmodified control. A fixed set of 4,416 interior onsets was used across every perturbation, avoiding clipping effects near recording edges.

The audio-only aligner searches ±250 ms in 10 ms steps. It scores Gaussian distance support (20 ms width) from annotation onsets to strong positive log-mel-change peaks, timed at physical window centers. Peaks use the existing median-plus-two-MAD threshold and 30 ms separation. Confidence requires at least 50% one-to-one support within 30 ms, a score margin of at least 0.05 over alternatives at least 50 ms away, and an optimum away from the search boundary. No model predictions enter alignment selection.

The predefined feasibility checks required 90% of unmodified proposals to remain within 20 ms, 90% of injected cases to return within 20 ms of the original timeline, and at least 50% confidence coverage on unmodified examples.

Screen-passed labels are only provisional anchors, not verified ground truth. Thus return-to-original error measures consistency with those anchors, not absolute acoustic truth. Relative recovery compares each perturbed proposal with the proposal on its unmodified example. A translation-based aligner can perform well on that relative test even when its baseline alignment is wrong.

## Calibration results

| Check | Result |
| --- | ---: |
| Injected cases | 1,026 |
| Relative recovery within 20 ms | 996/1,026 (97.1%) |
| Return to original timeline within 20 ms | 267/1,026 (26.0%) |
| Median absolute return-to-original error | 40 ms |
| Unmodified proposals staying within 20 ms | 45/171 (26.3%) |
| Unmodified recordings proposed to move by more than 20 ms | 126/171 |
| Confidence-approved unmodified proposals | 152/171 |
| Confidence-approved proposals staying within 20 ms | 42/152 |

The restoration and unmodified-stability gates failed. High relative shift recovery and broad confidence coverage do not make this a trustworthy repair method. These confidence thresholds are engineering heuristics, not calibrated probabilities.

The median signed correction on unmodified recordings is +40 ms; 107 proposals move later by more than 20 ms and 19 move earlier by more than 20 ms. The known 32 ms difference between physical window centers and legacy frame timestamps explains part of the tendency but not the full inconsistency: subtracting 32 ms as a diagnostic coordinate adjustment leaves only 73/171 within 20 ms of the original timeline. That sensitivity check was not adopted as a correction policy or used to rerun selection.

## How timing changes apparent model errors

The decoder's predictions were held fixed. Only in-memory annotation copies changed:

| Annotation perturbation | Strict correct-pitch onset matches | Strict repeated matches |
| --- | ---: | ---: |
| Original timeline | 1,919 | 297 |
| -80 ms | 874 | 107 |
| +80 ms | 499 | 33 |

This demonstrates that timing offsets can create large apparent accuracy losses without any change in the model. It does not establish how many errors in the unmodified dataset are actually annotation errors.

Applying the acoustic proposals to unmodified annotation copies would change those counts to 1,309 onset matches and 149 repeated matches. That is another reason not to adopt them on this evidence. However, model agreement is not ground truth either: the model was trained on related annotations, so disagreement cannot by itself prove a proposed acoustic correction is wrong.

## Decision

Do not relabel flagged recordings or scale training using this aligner. Its calibration did not pass, so the conditional next step of generating corrections for flagged examples was not performed. Decoder tweaks remain paused.

The next useful calibration source is independently known attack timing—such as automatically generated audio/MIDI pairs—rather than treating screened real annotations as exact truth. That can test timestamp conventions and recovery error directly. It would still need a separate check for transfer to real humming; this experiment does not establish that a synthetic calibration will solve real alignment.

## Evidence and reproduction

`data/local-tests/alignment-calibration-v1/` contains the fixed plan, runnable experiment, per-recording injected shifts and proposals, confidence evidence, match-count sensitivity, gate results, and provenance. Validation checks all 171 keys and seven cases per recording, no empty eligible-onset sets, and unchanged decoder/metric source hashes.

Run `python /audit/run.py` in `myproducer-poc:hum-song-pyin` with networking disabled, `PYTHONPATH=/app`, `backend` read-only at `/app`, `cleaner-onsets-v1` read-only at `/cache`, and a copy of this artifact directory writable at `/audit`. The script uses cached training features and in-memory reference copies; it never writes source annotations. No manual recordings or labeling are needed.
