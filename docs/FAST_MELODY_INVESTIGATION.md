# Fast Melody End-to-End Investigation

Date: 2026-09-20

## Decision

POC #1.2 failed its listening gate. Direct listening found current A better than both the rejected Timing Improved B and focused fast-phrase C. Do not promote either candidate. Cleaner v2 remains the production default and POC #3 remains unstarted.

Fast-note fidelity is an unresolved POC #1 product blocker. The focused fast-phrase candidate described below is available for direct listening but is not promoted.

## Priority Repro

No new recording was persisted during the failed listening session. The priority repro is therefore the most recently created stored Quick Steps recording:

- Recording: `c688e5f0-3d03-4ca2-b192-1cec0ad8d854`
- Analysis: `8263116e-fb7e-4285-b914-4c19d3a64502`
- Reference: Quick Steps `[C, D, E, F, G, A]`
- Original: `data/evaluation-runs/c688e5f0-3d03-4ca2-b192-1cec0ad8d854/original.webm`
- Normalized analysis audio: `data/evaluation-runs/c688e5f0-3d03-4ca2-b192-1cec0ad8d854/analyses/8263116e-fb7e-4285-b914-4c19d3a64502/normalized.wav`

## Stage Trace

### Original and Onset Evidence

The recording is a 2.7-second monophonic phrase. Persisted pYIN frames show six performed attack regions around `0.418`, `0.824`, `1.161`, `1.509`, `1.846`, and `2.183` seconds. Onset detection is therefore not the first failure for this recording.

The performed note enters before pYIN confidence stabilizes. The first C3 attack has onset strength up to `1.0` around `0.441` seconds, but voiced probability does not exceed the production `0.60` gate until `0.569` seconds. The same pattern recurs at later transitions.

### Basic Pitch

Basic Pitch finds the six lower melody pitches but also emits an overlapping D5 harmonic:

| Event | Start | End |
| --- | ---: | ---: |
| C3 | 0.592 | 0.743 |
| D3 | 0.801 | 1.057 |
| D5, spurious overlap | 0.801 | 0.975 |
| E3 | 1.254 | 1.393 |
| F3 | 1.451 | 1.718 |
| G3 | 1.823 | 2.056 |
| A3 | 2.138 | 2.660 |

Basic Pitch confirms phrase density and approximate attacks but is not accurate enough to supply output notes. It scores 88.0% with one extra note, versus 98.7% when current cleaner v2 is replayed from the same pYIN frames.

### pYIN and Cleaner Segmentation

All six pitch identities have stable high-confidence runs. Cleaner v2 correctly recovers `[C3, D3, E3, F3, G3, A3]`, but `_smoothed_pitches()` removes low-confidence attack and release frames before segmentation. Note extents become confidence islands rather than performed note extents:

| Note | Acoustic attack | Current start | Current end | Start latency | Gap to next note |
| --- | ---: | ---: | ---: | ---: | ---: |
| C3 | 0.418 | 0.569 | 0.697 | 151 ms | 151 ms |
| D3 | 0.824 | 0.848 | 1.068 | 24 ms | 209 ms |
| E3 | 1.161 | 1.277 | 1.416 | 116 ms | 151 ms |
| F3 | 1.509 | 1.567 | 1.683 | 58 ms | 163 ms |
| G3 | 1.846 | 1.846 | 2.078 | 0 ms | 139 ms |
| A3 | 2.183 | 2.217 | 2.670 | 34 ms | - |

The rejected Timing Improved candidate backtracks E3, F3, and A3, but still leaves long inter-note holes. Its search window is about 81 ms and it reuses the repeated-note RMS-dip predicate for different-pitch transitions. That predicate is not valid for every legato pitch change, and the window cannot reach the C3 attack 151 ms earlier.

### Dropped and Merged Notes

Current cleaner v2 replay retains all six notes. The older persisted evaluation for this recording is stale and contains only D3, G3, and A3 because it predates adaptive short-note retention; it must not be mistaken for current cleaner output.

Tracing current output before short-note filtering, after filtering, after consolidation, and after merging yields the same six-note identity sequence. No adjacent notes are merged and no consolidation rule causes the audible failure.

### Playback Rendering

The smoothed renderer preserves supplied note boundaries and bridges only gaps up to 30 ms. Every current gap in this repro is 139-209 ms, so the renderer correctly releases to silence and restarts. Its 8 ms attack and 20 ms release affect timbre but cannot create the missing 100-200 ms spans.

Playback rendering is not the first failed stage. It makes the cleaner's clipped note extents audible.

### A/B/C Playback Investigation

The live evaluation API sends six notes for every variant in the expected `[C3, D3, E3, F3, G3, A3]` order. The playback timeout does not truncate the phrase: it fires 90 ms after the shared oscillator's planned stop. Switching increments a generation token, stops the old sources, clears the old timer, and gives the next variant a separate resumed `AudioContext`; stale async completion cannot close the current context.

The original comparison renderer did, however, schedule every variant through one oscillator and one gain node. C's zero-gap pitch boundaries changed oscillator frequency without starting a new gain envelope. Its later pitches were scheduled, but had no independent attacks and could be perceptually masked as one continuous tone gesture. B retained independent envelopes because its gaps exceed 30 ms; no missing or cancelled B event was found. Its listening failure is therefore authoritative candidate rejection, but not evidence of a missing scheduler event.

The comparison renderer now creates one triangle oscillator and one explicit attack/release envelope per note. This is a playback-only isolation fix: it does not change extraction, cleaner output, candidate boundaries, pitches, or note counts. Evaluation Mode exposes a fresh two-way comparison between production cleaner v2 and the focused boundary candidate. The candidate remains non-production pending listening.

## Exact Root Cause

For the priority repro, the first failure is cleaner segmentation:

1. pYIN contains all six stable pitch identities and onset evidence.
2. The confidence gate discards low-confidence attack and release frames.
3. The cleaner uses the surviving stable frames as note extents.
4. The rejected timing candidate adjusts only some starts and does not reconstruct phrase boundaries.
5. Consolidation leaves the six confidence islands unchanged.
6. Playback accurately renders the resulting holes.

The root cause is not Basic Pitch, note consolidation, polyphony, or oscillator scheduling. It is the use of high-confidence F0 frames for both pitch identity and temporal extent.

## Generality

The underlying vulnerability is general to fast melodies, but the first failed stage varies by recording:

| Recording | Current result | First limiting evidence |
| --- | --- | --- |
| `c688e5f0...` | 6/6 pitches, clipped extents | Cleaner segmentation |
| `c9fb60dd...` | 5 notes with substitutions | pYIN lacks stable contiguous runs for two expected pitches |
| `053be030...` | 2 notes | pYIN has no high-confidence expected D3 and only two high-confidence E3 frames; cleaner also drops short evidence |

A cleaner-only change can repair the `c688...` timing holes. It cannot reliably reconstruct pitch identities absent from pYIN in the other two recordings without guessing from the reference. Fast is still the weakest conservative category and remains a product blocker.

## Focused Candidate

The smallest justified candidate repairs boundaries only when all of these are true:

- At least two consecutive transitions form a coherent rapid run.
- Adjacent notes have different pitches.
- The left note is at most 350 ms.
- The confidence-created gap is at most 230 ms.
- The gap contains a qualifying onset.
- Median gap RMS remains at least 25% of the local RMS peak.

For a qualifying run, stable pYIN still determines pitch identity. Onset evidence determines transition boundaries. The candidate does not lower voiced probability, add notes, delete notes, transpose pitches, or bridge same-pitch rests.

On the promoted 32-recording snapshot, the rule changes only `c688e5f0...`:

| Note | Current | Focused candidate |
| --- | --- | --- |
| C3 | 0.569-0.697 | 0.441-0.836 |
| D3 | 0.848-1.068 | 0.836-1.184 |
| E3 | 1.277-1.416 | 1.184-1.532 |
| F3 | 1.567-1.683 | 1.532-1.846 |
| G3 | 1.846-2.078 | 1.846-2.206 |
| A3 | 2.217-2.670 | 2.206-2.670 |

Automated results:

- Changed recordings: 1/32.
- Changed note identities or counts: 0.
- Regressed recordings: 0.
- Priority repro Melody Match: 98.7% to 99.2%.
- Full average: 81.48% to 81.50%; median unchanged at 87.70%.
- Timeline overlap, duplicate, invalid-duration, and near-zero issues: 0.

These results justify direct listening, not promotion. Evaluation Mode exposes Original, Basic Pitch, `A - Current Smoothed`, `B - Rejected Timing`, and `C - Fast Phrase Fix` through the same renderer.

## Blocker Status

Open. The focused candidate may repair the priority repro's boundary holes, but the broader fast category still includes unreliable pitch extraction. Close the blocker only after:

1. Direct listening confirms C is closer than A and B on the priority repro.
2. Additional natural fast recordings demonstrate reliable pitch identity and boundary recovery.
3. The full slow, sustained, repeated, duration, direction, jump, and returning regression gates remain clean.
