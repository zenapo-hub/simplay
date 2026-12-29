# Onset training target correction

Date: 2026-12-01

## Implemented change

`onset-targets/2` fixes target generation in `backend/app/learned_transcriber.py`:

- A note that begins before the recording no longer creates an attack at frame
  zero. Its overlapping pitch activity is retained.
- Notes that ended before the recording no longer create phantom pitch frames.
- Target kernels cannot leak an out-of-recording attack into the recording.
  This also prevents negative slice endpoints from labeling most of a clip as
  positive in the three-frame target builder.
- Event-window accounting excludes the same cropped attacks and distinguishes
  exclusions before and after the audio.
- The new `single_frame` recipe marks exactly one 10 ms frame per distinct,
  in-range onset, including same-pitch repeated notes. Duplicate annotations on
  the same frame map to one binary target. Historical target shapes remain
  available for comparisons, with the clipping corrections applied.

This is a target-construction fix and a new training recipe, not an automatic
correction of the underlying MIDI annotation timestamps. No individual note
was moved to an acoustic peak and no original MIDI/alignment file was rewritten.

The single-frame recipe requires a framewise loss. Training rejects pairing it
with the existing event-window losses, because those ignore frame targets.
Training evaluation scores the new recipe against its single-frame target, and
checkpoints/history identify the target version. New point-target F1 values
must not be compared directly with historical three-frame F1 values.

## Audit of the existing manifest

All 512 TRAIN-fit and 128 TRAIN-dev recordings were audited using their original
MIDI, persisted global alignment, and audio header lengths. VALID and TEST audio
and labels were not accessed.

| Measure | TRAIN-fit | TRAIN-dev |
| --- | ---: | ---: |
| Recordings | 512 | 128 |
| Recordings with corrected three-frame labels | 78 | 19 |
| Old positive three-frame labels | 41,520 | 9,967 |
| Corrected positive three-frame labels | 41,286 | 9,910 |
| Single-frame positive labels | 13,764 | 3,304 |
| Onsets before the recording, excluded | 122 | 32 |
| Onsets beyond the feature grid, excluded | 16 | 4 |
| Changed pitch-label frames | 0 | 0 |
| Alignments at the ±750 ms search boundary | 100 | 30 |

The correction removes 291 false positive target frames in 97 recordings.
Different pre-audio annotations previously collapsed onto the same frame-zero
target, so excluded annotation counts are not the same as changed frame counts.
Single-frame targets agree exactly with the corrected canonical event frames
on all 640 recordings.

The 130 alignment-boundary cases remain included and are still an uncertainty
slice for future evaluation. The audit does not establish their audible onset
times or silently discard those speakers/examples.

## Running the recipe

The existing TRAIN-only weighted training command now accepts:

```text
python -m app.learned_transcriber train-weighted-onset \
  --data-root /app/data/benchmarks/humtrans/source \
  --artifact-root /app/data/benchmarks/humtrans/learned \
  --onset-target-kind single_frame \
  --run-name single-frame-targets-v2 \
  --epochs 5
```

This command uses the existing trainer's architecture and 512/128 manifest,
positive weight 10, and no VALID evaluation. It does not fine-tune the temporal
checkpoint automatically. For temporal-head fine-tuning, the Python `train`
API already accepts `TrainingConfig(onset_head="temporal_conv64",
initialization_checkpoint=..., freeze_non_onset_parameters=True,
onset_target_kind="single_frame", onset_pos_weight=10.0, run_name=...)`.
Use `evaluate_valid=False` for that development run. The smoke check described
in the evidence uses this temporal architecture with a smaller fixed sample.

## Verification

Five target-generation cases failed on the original implementation for the
intended reasons. After correction, 57 focused tests pass, covering clipping,
repeated attacks, target shapes, incompatible losses, CLI selection, dataset
boundaries, onset accounting, and the learned transcriber.

Evidence and reproducible audit/smoke scripts are stored under
`data/local-tests/onset-targets-v2/`. The smoke comparison starts both recipes
from the same frozen temporal checkpoint, caches the same encoder/GRU output,
and updates only the onset head on 16 fixed TRAIN-fit recordings for five
epochs. Eight fixed TRAIN-dev recordings are measured separately. Both use
positive weight 10, learning rate 0.001, seed 1701, and the same decoder.
Keeping the class weight fixed while narrowing the targets reduces total
positive loss mass; this is part of the recipe change, not an isolated timing
correction. Full-scale training and production promotion are not part of this
change. No trained weights were saved or deployed by the smoke check.

At the fixed fifth epoch, the eight TRAIN-dev recordings produced:

| Common measure | Corrected three-frame recipe | Single-frame recipe |
| --- | ---: | ---: |
| Reference notes | 246 | 246 |
| Decoded notes | 425 | 322 |
| Mean ordered-pitch F1 | 62.28% | 69.02% |
| Frame F1 against the same single-frame labels | 10.20% | 11.93% |
| Matched repeated boundaries within 30 ms, exact pitch | 3 / 24 | 3 / 24 |

Repeated-boundary matching is one-to-one. This small development comparison
shows the sharper targets can be learned and reduce over-segmentation, but
does not establish broad quality or solve repeated-note timing (only 3/24
boundaries match). The fifth epoch was fixed, not chosen from the development
scores. Both target recipes use corrected clipping, so the comparison isolates
the target shape/positive-mass change from the clipping fix.

To reproduce, mount `backend/app` read-only at `/app/app`, `data` read-only at
`/app/data`, and a writable copy of the evidence directory at `/audit` in the
existing backend image; set `PYTHONPATH=/app`. Run `python /audit/audit.py` and
`python /audit/smoke.py`. The audit reads audio headers and MIDI; the smoke reads
only the specified TRAIN audio. Scripts, original source snapshot, per-recording
audit rows, all smoke epochs, and hashes are retained in that directory.
