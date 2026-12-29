# CREPE Missing-Pitch Recovery Evaluation

## Status

POC #1.5 adds an experimental candidate:

`E · pYIN + CREPE Missing-Pitch Recovery`

Production remains `pYIN + Cleaner v2`. Candidate E is available only in the evaluation API and A/E listening page. No production transcription, renderer, harmonization, routing, or POC #3 behavior changed.

The automated gate passes. Human A/E listening is open but not yet complete, so this report records technical recovery and safety results but does not claim perceptual rescue or production readiness.

## Recovery Policy

Candidate E starts with an exact copy of every production note. CREPE can only add a note when all of the following reference-blind checks pass:

- The CREPE full/Viterbi cache has a stable pitch run at a 0.55 frame threshold.
- The stable run lasts at least 120 ms.
- Median periodicity is at least 0.85.
- pYIN has no stable usable pitch run in the proposed region.
- RMS activity covers at least 40% of the region or onset strength is at least 0.25.
- Weak pYIN does not indicate an octave or harmonic alternative at 12, 19, or 24 semitones.
- The proposal does not overlap a production note or another accepted recovery.
- A nearby one- or two-semitone fragment is rejected within 150 ms of a pYIN note boundary.
- The merged output remains strictly monophonic.

Accepted note timing is restricted to the longest stable CREPE run. CREPE cannot delete, retune, move, shorten, extend, or split a pYIN-supported production note. Reference notes and expected answers are not inputs to proposal generation.

## Locked Cases

The table shows production pYIN pitches, all cleaned CREPE pitches at the recovery threshold, accepted E insertions, independent activity evidence, and the automated result. Pitch values are MIDI notes. `run` is the number of consecutive 10 ms CREPE frames.

| Recording | pYIN contains | CREPE contains | Accepted recovery evidence | Risk | Automated result |
|---|---|---|---|---|---|
| `7a010c32...` Quick Repeats | 50, 50, 52, 52 | 48, 48, 47, 50, 50, 52 | 48 at 1.28-1.60 s; 320 ms; run 32; periodicity 0.899; RMS 100%; onset 0.585 | No octave/harmonic evidence | Accepted; missing 2 to 1; score 74.8 to 85.5 |
| `b30bbb5b...` Quick Repeats | none | 48, 50, 52 | 48 at 1.08-1.34 s; 260 ms; run 26; periodicity 0.909; RMS 100%; onset 0.464 | No octave/harmonic evidence | Accepted; missing 6 to 5; score 0.0 to 40.8 |
| `f1873423...` Quick Jumps | 47, 55, 50, 60 | 46, 47, 55, 50, 51, 57, 52, 60 | 57 at 2.23-2.38 s and 52 at 2.55-2.76 s; runs 15/21; periodicity 0.927/0.908; RMS 100%; onset 0.294/0.328 | No octave/harmonic evidence | Accepted; missing 2 to 0; score 64.0 to 93.8 |
| `32714d02...` Quick Jumps | 55, 50, 60 | 46, 48, 55, 50, 57, 52, 60 | 46, 48, 57, 52; 120-210 ms; runs 12-21; periodicity 0.857-0.924; onset 0.399-1.000; RMS or onset gate passes | No octave/harmonic evidence | Accepted; missing 3 to 0; score 57.4 to 93.7 |
| `4ec53531...` Quick Jumps | 48, 49, 53, 61 | 47, 48, 53, 52, 48, 50, 61 | 50 at 2.47-2.62 s; 150 ms; run 15; periodicity 0.900; RMS 100%; onset 0.394 | No octave/harmonic evidence, but reference scoring indicates pitch ambiguity | Accepted by blind safety checks; missing 2 to 1, substitutions 2 to 4, score 53.3 to 53.0; listening required |
| `89cdcd01...` Quick Jumps | 61 | 47, 48, 53, 47, 61 | 47 at 1.09-1.29 s; 200 ms; run 20; periodicity 0.879; RMS 100%; onset 0.186 | No octave/harmonic evidence, but reference scoring indicates pitch ambiguity | Accepted by blind safety checks; missing 5 to 4, substitutions 0 to 1, score 40.8 to 38.1; listening required |
| `bd5426e5...` Quick Jumps | 60 | 48, 55, 48, 59, 49, 60 | 48 at 0.88-1.04 s; 160 ms; run 16; periodicity 0.877; RMS 100%; onset 0.470 | No octave/harmonic evidence | Accepted; missing 5 to 4; score 40.8 to 45.4 |
| `cac768a6...` Quick Jumps | 48, 60 | 48, 50, 57, 52, 60 | 50 at 1.56-1.74 s and 52 at 2.26-2.42 s; runs 18/16; periodicity 0.911/0.916; RMS 100%; onset 0.740/0.540 | No octave/harmonic evidence | Accepted; missing 4 to 2; score 45.5 to 63.5 |
| `ed4b43a6...` Quick Steps | 50, 52, 54, 55, 57 | 50, 52, 54, 55, 57 | No proposal survives duration, periodicity, activity, pYIN-support, and boundary checks | No accepted risk | Rejected; production preserved; missing remains 1; score remains 87.2 |

Technical recovery means at least one insertion passed the reference-blind safety policy. Eight of nine locked cases are technically changed. Six improve symbolically, two expose semitone ambiguity that must be decided by listening, and one is correctly left unchanged.

## Full Dataset Safety Sweep

| Measure | A · Production | E · Recovery | Change |
|---|---:|---:|---:|
| Fast mean melody score | 61.5 | 68.3 | +6.8 |
| Fast missing notes | 58 | 43 | -15 |
| New extra-note errors | - | 1 | +1 across 53 recordings |
| New substitution errors | - | 4 | +4 across 53 recordings |
| New octave errors | - | 0 | 0 |
| Changed controls | - | 0/30 | 0 |
| Changed sustained controls | - | 0/4 | 0 |
| Monophonic failures | - | 0 | 0 |
| Production-note preservation failures | - | 0 | 0 |

Eleven fast recordings change. All 30 non-fast controls are note-for-note identical to production. The four Sustained Pair scores remain exactly 99.9, 80.4, 100.0, and 99.9 under both A and E.

The one new extra-note error occurs in locked recording `32714d02...`. New substitution errors occur in `ddf1f17d...`, `4ec53531...`, and `89cdcd01...`. The latter two are the principal listening risks because symbolic score declines despite strong reference-blind evidence.

## Listening

The automated safety gate is open. The listening page is available at `http://localhost:3000/evaluation/recovery` and prioritizes changed locked cases before other fast recordings and controls.

It compares:

- Original
- A · Production
- E · Missing-Pitch Recovery

Judgments are append-only and version-bound to `crepe-missing-pitch-recovery/1`. Allowed choices are A better, E better, Same, and Neither is good enough.

Current listening results: 0 judgments. Technically recovered cases therefore have no confirmed perceptual rescues yet. Promotion remains blocked until multiple locked cases favor E, the Neither rate materially declines, and the two pitch-ambiguous locked cases are resolved by listening.

## Decision

Candidate E is substantially safer than full CREPE replacement: it retains part of CREPE's fast-note recall gain while producing zero control changes, zero sustained changes, zero new octave errors, zero polyphony, and zero production-note mutations. It is not safe enough for production yet because perceptual evidence is absent and two technically accepted locked insertions worsen symbolic pitch accuracy.

CREPE FALLBACK: PROMISING BUT NOT READY
