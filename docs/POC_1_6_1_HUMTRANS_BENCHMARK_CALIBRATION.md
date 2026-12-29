# POC #1.6.1: HumTrans Benchmark Calibration

## Scope

This calibration evaluates the existing 128-recording deterministic VALID sample from POC #1.6. Production remains `pYIN + Cleaner v2`; no extractor, Cleaner setting, inference path, or production output changed. TRAIN was not used. TEST remains permanently disabled for inference, scoring, ranking, tuning, review, and UI access.

The calibration writes evaluation metadata to the existing VALID artifacts. Inference had already completed before reference MIDI was loaded, and calibration does not re-run an extractor.

## Evaluation Alignment Only

For each recording, the benchmark derives waveform RMS activity on a 10 ms grid and thresholds it from that recording's 10th and 90th percentile energy. It identifies the first three-frame reliable activity run and searches a bounded `[-0.75 s, +0.75 s]` global reference shift that maximizes binary reference-note activity versus waveform-activity correlation.

The selected shift is applied to an evaluation copy of the complete reference timeline only. It never moves individual notes, changes pitches, changes note order, stretches time, or feeds reference information into pYIN, CREPE, Basic Pitch, Cleaner, or production output.

The alignment is deliberately labelled **evaluation alignment only**. It is a timing diagnostic, not a correction to HumTrans labels and not a future inference feature.

## Alignment Distribution

The 128-recording VALID sample produced these signed reference-to-audio shifts:

| Statistic | Value |
| --- | ---: |
| P10 | -186 ms |
| P50 / median | +190 ms |
| P90 | +750 ms |
| Minimum | -710 ms |
| Maximum | +750 ms |
| Absolute offset >100 ms | 80.5% |
| Absolute offset >200 ms | 56.2% |
| Absolute offset >300 ms | 35.2% |
| Absolute offset >500 ms | 27.3% |
| Median activity correlation | 0.459 |

Positive values shift the reference later to match waveform activity. The P90 and maximum hit the configured +750 ms search bound, so the global activity model is not sufficiently validated to treat aligned scores as a final quality gate.

## Raw And Aligned Results

All values are micro-averaged over the same 3,545 reference notes. RAW is the original unaligned result. ALIGNED uses the single audio-derived reference shift for that recording.

| Pipeline | RAW onset-only F1 | ALIGNED onset-only F1 | RAW onset+pitch F1 | ALIGNED onset+pitch F1 | RAW pitch-class F1 | ALIGNED pitch-class F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pYIN | 11.52% | 22.67% | 0.95% | 11.81% | 0.66% | 10.50% |
| CREPE | 16.01% | 25.95% | 1.83% | 10.24% | 1.07% | 9.95% |
| Basic Pitch | 14.51% | 29.58% | 1.26% | 11.81% | 1.03% | 12.18% |

Global reference/audio mismatch is therefore a major contributor to the original onset-plus-pitch scores. It is not the whole explanation: even after alignment, onset-plus-pitch F1 is at most 11.81% and all pipelines still have pervasive missing and extra-note classifications.

## Timing-Tolerant Identity Metrics

These metrics preserve note order but ignore absolute start time. Ordered pitch is an exact-semitone longest common subsequence; interval similarity is a longest common subsequence over adjacent semitone intervals. Duration ratio is estimated voiced-note duration divided by reference voiced-note duration.

| Pipeline | Ordered pitch F1 | Ordered pitch-class F1 | Interval similarity | Pitch recall ignoring onset | Mean note-count error | Duration ratio | Relative IOI MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pYIN | 45.54% | 66.63% | 49.38% | 41.65% | -7.90 | 0.59 | 227 ms |
| CREPE | 49.72% | 75.05% | 62.23% | 48.62% | -1.51 | 0.87 | 195 ms |
| Basic Pitch | 48.91% | 73.42% | 57.50% | 48.76% | -0.99 | 0.72 | 183 ms |

These results show that pYIN is not simply failing every HumTrans melody: it retains ordered pitch identity in roughly 42% of reference notes without onset constraints. It does, however, substantially under-segment and under-cover notes. CREPE has the strongest interval and pitch-class ordering evidence, while Basic Pitch has nearly equal timing-free pitch recall with a smaller average note deficit.

## Dominant Failures After Alignment

Alignment does not remove the structural errors. Every recording still has missing and extra classifications because the current 50 ms/offset rules remain strict and note coverage differs. After alignment:

| Pipeline | Missing | Extra | Octave | Substitution | Fragmentation | Unstable contour |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pYIN | 128 | 128 | 26 | 30 | 30 | 63 |
| CREPE | 128 | 128 | 33 | 55 | 35 | 10 |
| Basic Pitch | 128 | 128 | 35 | 45 | 8 | n/a |

The previous pYIN-versus-CREPE onset+pitch gap mostly disappears after global alignment: pYIN is 11.81% and CREPE is 10.24%. CREPE nevertheless retains stronger timing-free pitch-class and interval similarity. This supports a hypothesis worth testing later, not a production change or a claim that CREPE is categorically better on fast or jump melodies.

## Deterministic Manual Audit Set

`data/benchmarks/humtrans/results/audit_set.json` contains 20 deterministic VALID cases for review in `/evaluation/humtrans` when `ENABLE_HUMTRANS_REVIEW=1`.

- 10 female and 10 male recordings
- All ten speaker groups (`F01`-`F05`, `M01`-`M05`)
- Four audit focuses each for fast, slow, repeated, large-jump, and sustained phrases
- Each case exposes original humming, reference MIDI, pYIN notes/contour, and CREPE notes/contour

The manifest records manual review as pending. Automated metrics cannot truthfully confirm whether aligned overlays better match human listening; that requires a reviewer to inspect the stored cases.

## Future Tuning Metric

Do not use a single score. Once the alignment model is independently validated, future TRAIN/VALID experiments should report:

1. RAW and evaluation-aligned onset+pitch F1 separately.
2. Ordered pitch-class F1 and interval similarity as melody-identity measures.
3. Note-count error, duration ratio, missing/extra, octave, substitution, and fragmentation as structural diagnostics.
4. Relative inter-onset timing only after its aggregation and audit semantics are finalized.

The current global shift is bounded and saturates for a material tail of the sample. Combined with the pending manual audit, it is insufficient evidence to promote aligned onset metrics to the primary tuning gate.

INSUFFICIENT EVIDENCE
