# Existing pYIN pipeline versus the fixed learned model

2026-12-01. The learned model is the stronger quality baseline on this development set, but it produces substantially too many note segments. The result contradicts the earlier assumption that the existing pYIN pipeline would be the stronger baseline. Neither result establishes production readiness; no production behavior or weights were changed.

## Paired setup

Ran both pipelines on the same 128 persisted TRAIN-dev recordings, using the same unchanged activity-aligned references. All recordings were retained: 37 screen-passed and 91 flagged by the alignment audit. Their evidence fingerprints were checked before the run. No official VALID/TEST data was accessed, and no thresholds, timestamps, or checkpoints were selected based on these benchmark results.

- pYIN: the current Hum Song stable-pitch path, `track_pitch` followed by `stabilize_pyin_frames`, with documented Compose defaults: 22,050 Hz, 2,048-sample frames, 256-sample hops, voiced probability 0.60, and 80 ms pitch persistence. This is not the older cleaner or a newly tuned pYIN variant.
- Learned: the original fixed `fresh-repro-frozen-temporal-onset-v7-best-joint-min-pitch-accuracy-onset-f1.pt` checkpoint, with the current `onset-regions/2` decoder. Later experimental heads that failed acceptance were not substituted. Its SHA-256 is recorded in the results.

Both received the same 16 kHz PCM16-normalized audio, following the web upload preprocessing convention. Learned features and predictions were recomputed; cached learned outputs were not used for timing. Pipeline order alternated between recordings. Timings include common normalization, audio loading/resampling, feature extraction, inference, and segmentation. They exclude HTTP handling, quality scoring, MIDI/render export, and learned model loading. Dependencies were warmed and learned weights remained resident, with two Torch CPU threads. These are single-run warm CPU measurements, not cold-start web latency or a hardware-independent speed guarantee.

## Overall results

| Metric, all 128 recordings | pYIN stable | Learned |
| --- | ---: | ---: |
| Mean voiced-frame pitch accuracy | 27.65% | 59.92% |
| Mean ordered-pitch F1 | 46.51% | 61.13% |
| Exact-pitch repeated boundaries within 30 ms | 39/454 | 128/454 |
| Exact-pitch repeated boundaries within 100 ms | 127/454 | 270/454 |
| Exact-pitch note boundaries matched within 30 ms | 199 | 890 |
| Unmatched estimated boundaries | 3,170 | 4,757 |
| Unmatched reference boundaries | 3,143 | 2,452 |
| Emitted notes, against 3,342 references | 3,369 | 5,647 |
| Sum of per-recording excess note counts | 332 | 2,321 |
| Sum of per-recording note-count deficits | 305 | 16 |
| Mean missed voiced-frame rate | 42.39% | 6.64% |
| Median processing time per recording | 2.63 s | 1.91 s |
| 95th-percentile processing time | 4.82 s | 3.35 s |
| Total processing time / total audio duration | 0.213 | 0.146 |

Pitch and melody scores are macro averages across recordings. Boundary counts are pooled. Pitch accuracy includes voiced-reference frames where the system misses voicing; overall frame accuracy including silence is separately saved in the JSON. Repeated-boundary counts exclude attacks outside the actual audio duration, identically for both methods.

Unmatched boundaries combine pitch errors, timing errors, omissions, and extra segmentation. They are not pure split/missed-note counts. Per-recording count excess and deficit provide additional segmentation indicators but do not establish one-to-one musical errors. pYIN's near-correct aggregate note count conceals substantial pitch, timing, and voicing errors.

## Alignment confidence groups

| Group and metric | pYIN stable | Learned |
| --- | ---: | ---: |
| Screen-passed 37: mean pitch accuracy | 33.87% | 74.67% |
| Screen-passed 37: mean ordered-pitch F1 | 46.09% | 68.55% |
| Screen-passed 37: strict repeated matches | 3/93 | 45/93 |
| Screen-passed 37: unmatched estimates / references | 972 / 871 | 1,183 / 557 |
| Flagged 91: mean pitch accuracy | 25.12% | 53.92% |
| Flagged 91: mean ordered-pitch F1 | 46.68% | 58.11% |
| Flagged 91: strict repeated matches | 36/361 | 83/361 |
| Flagged 91: unmatched estimates / references | 2,198 / 2,272 | 3,574 / 1,895 |

The learned advantage in pitch, melody, and repeated attacks holds in both groups. Alignment screening is not verified annotation ground truth. The learned checkpoint and subsequent work have used this development set, so it is not an untouched test and is not speaker-disjoint. These results support choosing a research baseline, not making a final generalization claim.

## Decision

Use the learned model as the stronger research baseline rather than assuming pYIN is better. Its next measurable problem is excessive segmentation: test decoder stability against pitch fluctuations while protecting genuine repeated attacks, with unchanged references and explicit limits on lost notes and melody quality. Do not deploy automatically based on this comparison. The existing pYIN service remains unchanged, and no new decoder or training experiment was run here.

## Verification and reproduction

Artifacts are in `data/local-tests/pyin-vs-learned-v1/`: runnable benchmark, per-recording notes/scores/timings, group summaries, entry-point verification, and provenance hashes. Both normal transcription entry points were checked against the first benchmark recording; outputs must match exactly. All 128 recording keys are unique and subgroup counts reconcile with overall totals.

Run `python /audit/run.py` in `myproducer-poc:hum-song-pyin` with networking disabled, `PYTHONPATH=/app`, `backend` read-only at `/app`, project `data` read-only at `/app/data`, and a copy of the artifact directory writable at `/audit`. Run `python /audit/verify.py` afterward. Use a copy to preserve original results. No training, relabeling, manual recordings, or user ratings are required.
