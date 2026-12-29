---
name: segmentation-diagnostics
description: Use when fast notes disappear, notes merge, sustained notes split, repeated attacks fail, or raw pYIN pitch looks usable while Melody Cleaner notes are wrong.
---

# Segmentation Diagnostics

Find the exact stage and cleaner decision that caused a note-level failure before changing thresholds or code.

## Workflow

1. Identify the recording, linked raw analysis, evaluation, reference, and active cleaner settings.
2. Align expected reference notes after the evaluator's selected global transposition.
3. Inspect the failure interval frame by frame:
   - raw fractional MIDI pitch
   - F0 in Hz
   - voiced flag and voiced probability
   - normalized onset strength
   - RMS/energy
   - cleaned note start, end, pitch, and boundary source
4. Reconstruct the relevant cleaner decisions: confidence rejection, median smoothing, stable-pitch confirmation, gap handling, minimum duration, onset/RMS attack confirmation, and post-clean merge or drift consolidation.
5. Determine where the expected note first became unavailable.
6. Classify the failure as one or more of:
   - `SHORT_NOTE_DROPPED`
   - `NOTES_MERGED`
   - `NOTE_SPLIT`
   - `ONSET_NOT_DETECTED`
   - `GAP_MERGED`
   - `PITCH_TRANSITION_DELAYED`
   - `MIN_DURATION_TOO_AGGRESSIVE`
   - `OCTAVE_SPIKE`
   - `OTHER`
7. Record concrete frame counts, timestamps, threshold comparisons, and cleaner branches. Do not infer the cause from score alone.

## Required Distinction

Separate pitch extraction failures from segmentation failures:

- **Pitch extraction failure:** the expected contour is absent or unreliable in raw pYIN/F0 evidence.
- **Segmentation failure:** usable raw pitch or attack evidence exists, but cleaner state transitions lose, merge, split, or invent a note.

Do not blame the cleaner when the user clearly sang a different contour, omitted a note, or the recording is associated with the wrong reference. Treat Basic Pitch only as a diagnostic cross-check.

## Handoff

If a cleaner failure is proven, provide a narrow hypothesis and the smallest relevant parameter or logic surface to `cleaner-optimization`. If extraction is the blocker, document the evidence without automatically adding another pitch model.
