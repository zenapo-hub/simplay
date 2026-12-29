# CREPE Pitch Extractor Evaluation

## Scope

POC #1.4 compares production `pYIN + Cleaner v2` with `torchcrepe + Cleaner v2` on the same 53 persisted recordings. The comparison changes pitch extraction only. Segmentation rules, note cleaning, MIDI rendering, harmonization, reference melodies, and production behavior remain unchanged.

The dataset contains 23 fast recordings, four sustained controls, and 26 other controls. Nine fast recordings were locked before this POC because production pYIN lacked required pitch evidence; those recordings contain 30 production missing-note errors.

## Configurations

The primary CREPE run used:

- `torchcrepe==0.0.24`
- Full model
- Viterbi decoding
- 16 kHz audio
- 160-sample / 10 ms hop
- 1024-sample analysis frame
- 65.4-1046.5 Hz range
- Three-frame periodicity median filter
- 0.27 periodicity threshold

Raw CREPE frames were cached before thresholding. Periodicity thresholds from 0.15 through 0.75 were evaluated without rerunning inference. Full-model Viterbi at 5 ms and full-model weighted argmax at 10 ms were also evaluated. These alternatives changed the tradeoff but did not clear the control-protection gate.

| Configuration | Threshold | Fast average | Control average | Material control regressions | Octave diagnostics | Locked cases with recovered evidence |
|---|---:|---:|---:|---:|---:|---:|
| Production pYIN | 0.60 pYIN confidence | 61.5 | 81.9 | - | 2 | - |
| CREPE full, Viterbi, 10 ms | 0.27 | 72.5 | 74.4 | 19/30 | 2 | 5/9 |
| CREPE full, Viterbi, 10 ms | 0.55 | 73.1 | 74.3 | 17/30 | 1 | 5/9 |
| CREPE full, Viterbi, 5 ms | 0.55 | 72.7 | 76.1 | 15/30 | 0 | 4/9 |
| CREPE full, weighted argmax, 10 ms | 0.27 | 72.9 | 71.6 | 21/30 | 4 | 5/9 |

A material control regression in this table means a melody-match decline greater than two points relative to production.

## Fast-Melody Result

The primary CREPE configuration substantially improves fast symbolic recall:

| Metric | Production pYIN | CREPE | Change |
|---|---:|---:|---:|
| Mean fast melody match | 61.5 | 72.5 | +10.9 |
| Fast missing notes | 58 | 22 | -36 |
| Fast extra notes | 0 | 7 | +7 |

The result is subtype-dependent:

| Fast subtype | Recordings | Production average | CREPE average | Change | Production missing | CREPE missing |
|---|---:|---:|---:|---:|---:|---:|
| Quick Jumps | 7 | 53.9 | 72.9 | +19.0 | 23 | 1 |
| Quick Repeats | 9 | 53.7 | 57.4 | +3.7 | 26 | 20 |
| Quick Steps | 7 | 79.2 | 91.4 | +12.2 | 9 | 1 |

CREPE therefore does recover real pitch material that pYIN misses, especially in Quick Jumps and Quick Steps. It does not solve fast repeated-note segmentation: Quick Repeats retain 20 missing notes because a frame-level pitch extractor cannot by itself separate repeated events at the same pitch.

## Locked Failures

The locked-case audit uses time-aligned surviving pYIN frames to infer each performance's transposition. It deliberately does not use deletion-biased sequence alignment; doing so incorrectly shifts the expected pitch when the opening identity is what pYIN missed.

At the primary setting, CREPE supplies stable, time-aligned evidence in five of nine locked recordings. It recovers eight of 38 reference event windows that lack stable pYIN support. This 38-window diagnostic is broader than the original 30 dynamic-alignment missing-note errors and should not be read as the same denominator.

The evidence is useful but incomplete. Several locked Quick Jumps change from omissions to wrong semitone substitutions, and one retains an octave diagnostic. CREPE removes many deletion errors without reliably preserving the intended pitch identity in every recovered region.

## Control Regressions

The primary candidate fails the control-protection gate:

- Mean non-fast control score falls from 81.9 to 74.4.
- 19 of 30 non-fast controls regress by more than two points.
- Sustained Pair falls from 95.1 to 70.0 on average.
- CREPE introduces five extra notes across the four Sustained Pair controls.
- Repeated Three falls from 80.6 to 69.8 on average.
- Step Up falls from 96.1 to 81.8 on average.
- All outputs remain strictly monophonic.

Increasing the periodicity threshold does not protect the controls. A 0.55 threshold slightly improves the fast average but still regresses 17 controls. Halving the hop to 5 ms reduces the regression count to 15 and removes octave diagnostics at 0.55, but still lowers the aggregate control score by 5.8 points and recovers evidence in fewer locked cases.

## Listening Gate

The Original / A / D listening UI was not exposed and no D judgments were collected. The candidate had to preserve controls before listening could justify promotion. Every sensible extractor-only configuration failed that prerequisite, so a listening round would spend human evaluation effort on a candidate that is already ineligible.

Production remains `pYIN + Cleaner v2`. CREPE remains isolated to the evaluation API and cache. No automatic routing, extractor mixing, pitch voting, Basic Pitch identity import, renderer change, or harmonization change was introduced.

KEEP PYIN: CREPE FAILS CONTROL-PROTECTION GATE
