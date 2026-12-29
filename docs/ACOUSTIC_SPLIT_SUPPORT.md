# Acoustic support for same-pitch splits

2026-12-01: tested a fixed audio-support rule while leaving pitch-change logic unchanged. It retained all previously correct repeated-attack matches but removed very few boundaries and lost one correct reference pitch-change match. It failed the complete preservation gate and was not integrated into the decoder.

## Fixed evidence rule

A same-pitch boundary is supported if either:

- A positive log-mel spectral-change peak occurs within 50 ms. Peaks must exceed the recording median plus twice its median absolute deviation and be at least three frames apart.
- Relative mel-band energy shows a contrast of at least 3 dB between the minimum in [-80, +20] ms and maximum in [-20, +50] ms around the boundary.

Both features use physical window-center timestamps (+32 ms for the existing 1,024-sample, 16 kHz windows). The energy measure is a relative mel-power proxy, not waveform RMS or verified attack evidence. Its overlapping windows measure local contrast and do not establish a causal dip/recovery sequence. Neither feature uses annotations to determine support. Thresholds were fixed before profiling and were not swept.

Correct controls are same-pitch decoder splits that match annotated repeated attacks within 30 ms at the correct pitch. Suspected false controls are unmatched same-pitch splits more than 100 ms inside a reference note of the same pitch. Other same-pitch splits are retained as a separate category; they are not presumed false.

## Does the evidence distinguish the groups?

| Group | Events | Supported | Unsupported |
| --- | ---: | ---: | ---: |
| TRAIN-fit: correct repeated attacks | 208 | 208 | 0 |
| TRAIN-fit: suspected interior splits | 486 | 461 | 25 |
| TRAIN-dev: correct repeated attacks at same-pitch decoder splits | 114 | 114 | 0 |
| TRAIN-dev: suspected interior splits | 339 | 332 | 7 |

Profiling used the fixed 171-recording unfiltered TRAIN-fit subset and all 128 unchanged TRAIN-dev recordings. The training feasibility gate passed: no correct control was unsupported, and some suspected false splits were unsupported. That justified testing this one fixed suppression rule.

However, acoustic support is widespread in both groups. The rule rejects only seven of the 339 suspected interior development splits. This demonstrates weak discrimination for this particular feature combination, not that all those splits are legitimate or that all acoustic approaches will fail. Amplitude/spectral changes can occur within a musical note, and reference annotations remain uncertain.

The 114 development controls above are the correctly detected repeated reference events specifically emitted as same-pitch contiguous splits. The full decoder has 128 correct repeated matches, including matches emitted through other boundary mechanisms; the complete comparison below protects all 128.

## Suppression comparison

The candidate merges only contiguous, equal-pitch decoded notes whose shared boundary lacks support. It never changes onset logits, pitch selection, silence boundaries, or pitch-transition rules. An exact canonical-timeline assertion verified identical pitch and voicing over time for every recording.

| All 128 development recordings | Current decoder | Acoustic-support filter |
| --- | ---: | ---: |
| Emitted notes | 5,461 | 5,432 |
| Unmatched estimated boundaries | 4,577 | 4,549 |
| Ordered-pitch F1 | 61.84% | 61.97% |
| Strict repeated-attack matches | 128/454 | 128/454 |
| All strict exact-pitch boundary matches | 884 | 883 |

All individually correct repeated attacks were retained. One previously correct reference pitch-change event was lost (`M03_0439_0001_1_DD`, reference index 21). This can happen without changing the pitch timeline: a same-pitch predicted split may be the boundary that matches a reference pitch change. Protecting decoded pitch transitions alone does not guarantee preserving such matches.

On the 37 screen-passed development recordings, only one boundary was removed, strict repeated matches stayed at 45/93, and melody F1 rose from 69.38% to 69.41%. The lost reference event was in the flagged group. The policy was nevertheless judged on the unchanged full set, so the candidate failed the gate. No flagged recordings were dropped to obtain a passing result.

## Decision and verification

Keep the current decoder unchanged. This simple support rule has limited reach and fails the no-lost-correct-event requirement. No new threshold, training run, relabeling, or production integration followed this result.

Artifacts are in `data/local-tests/acoustic-split-support-v1/`: the profiling script, per-boundary audio evidence, fixed policy, comparison script, per-recording scores and removed boundaries, event-preservation checks, and provenance. The profiling run reproduces all 2,092 same-pitch boundaries and all 339 suspected interior splits from the earlier diagnosis. The comparison independently reproduces support decisions from audio features, verifies identical pitch/voicing timelines, and records individual-event losses. No application code was modified.

Reproduce offline in `myproducer-poc:hum-song-pyin` with `PYTHONPATH=/app`, `backend` read-only at `/app`, `cleaner-onsets-v1` read-only at `/cache`, and a copy of this artifact directory writable at `/audit`. Run `python /audit/run.py`, then `python /audit/compare.py`. No official VALID/TEST data, manual recordings, or user ratings are required. These remain exploratory development results, not an untouched generalization test.
