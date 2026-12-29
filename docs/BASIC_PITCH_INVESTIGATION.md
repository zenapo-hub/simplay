# Basic Pitch Perceptual Similarity Investigation

Date: 2026-09-19

## Scope

This investigation compares immutable artifacts from promoted POC #1 batch `64a563b5-23f3-48c8-a9b2-b9a465ce6c88` across:

- original normalized recordings and their RMS/onset evidence
- persisted Basic Pitch notes
- promoted `melody-cleaner/2` notes
- the same clean notes through the single-voice smoothed browser renderer

No extractor, cleaner, evaluator, MIDI, harmonizer, or POC architecture changed. Smoothed playback changes rendering only, so its symbolic values are identical to Clean Melody.

## Symbolic and Perceptual Measures

Symbolic correctness asks whether one ordered monophonic note sequence matches the intended reference. Perceptual similarity asks whether playback resembles the timing, activity, phrasing, and pitch gesture of the original performance, even when its event representation is not a valid clean melody.

| Measure | Basic Pitch | Clean Melody |
| --- | ---: | ---: |
| Total notes | 267 | 145 |
| Mean notes per recording | 8.34 | 4.53 |
| Mean Melody Match | 57.94% | 81.48% |
| Extra / missing / substitutions | 118 / 6 / 39 | 5 / 15 / 31 |
| Recordings with polyphony | 24 / 32 | 0 / 32 |
| Overlapping note pairs | 89 | 0 |
| Time at polyphony of at least two | 14.052 s | 0 s |
| Median note duration | 310 ms | 455 ms |
| Median positive gap | 116 ms | 186 ms |
| High-confidence pYIN coverage | 82.5% | 87.7% |
| Mean timeline duty cycle | 59.5% | 53.1% |

The normalized recording activity duty cycle averages 57.3%. Basic Pitch was closer to that activity envelope on 18 of 32 recordings, although Clean Melody followed high-confidence pYIN activity more closely. Basic Pitch therefore often preserves audible occupancy while representing it with too many events.

Basic Pitch is boundary-high-recall and low-precision:

- 75.5% of clean onsets have a Basic Pitch onset within 100 ms.
- Only 56.2% of Basic Pitch onsets have a clean onset within 100 ms.
- 52.2% of Basic Pitch gaps are at most 120 ms, versus 12.9% for Clean Melody.
- 23 zero-gap same-pitch Basic Pitch boundaries split sustained tones without a new attack.
- 91 Basic Pitch notes lack high-confidence exact-pitch support over at least half their span.
- 61 Basic Pitch notes are at least 11.5 semitones above concurrent pYIN evidence and are predominantly octave/harmonic artifacts.

## Representative Diagnostics

### Fast phrase retained: `053be030-559b-4c14-b6fc-b56bf1fc3ed0`

- Analysis: `e438e9f2-ecd3-4500-851f-cce70c6e0d00`.
- Basic Pitch: six notes, no overlap, Melody Match 74.6%, pitches `[48, 49, 51, 53, 57, 56]`.
- Clean Melody: two notes, Melody Match 45.8%, pitches `[48, 57]`, with a 1.521 s internal gap and four missing reference events.
- Original evidence: middle candidates have onset peaks 0.477 and 0.575 with locally plausible pYIN up to 0.76, but exact pitch remains stable for only 43% and 39% of their Basic Pitch spans.
- Diagnosis: Basic Pitch sounds closer because it retains event density, phrase rhythm, and approximate transitions. Its individual pitches remain imperfect. This is the strongest evidence for useful high-recall timing information.

### Fast phrase already clean: `c688e5f0-3d03-4ca2-b192-1cec0ad8d854`

- Analysis: `8263116e-fb7e-4285-b914-4c19d3a64502`.
- Basic Pitch: seven notes, Melody Match 88.0%; the six-note main contour is correct but includes a simultaneous MIDI 74 harmonic.
- Clean Melody: six monophonic notes, Melody Match 98.7%, exact reference contour.
- Basic Pitch main-note starts differ from clean starts by `+23, -47, -23, -116, -23, -79` ms and produce a slightly better duration score, 89.9% versus 86.9%.
- Diagnosis: Basic Pitch can preserve earlier attacks and performance timing, but the overlapping note 24 semitones above the intended D3 is an unsupported harmonic artifact.

### Sustained fragmentation: `7d81b444-dbe2-4bde-bf5a-a6b1784b50c8`

- Analysis: `0b12cb78-c3de-418f-b57d-f2bb6d9a8ec5`.
- Basic Pitch: seven notes, Melody Match 44.9%; three contiguous MIDI 48 fragments and four MIDI 55 fragments.
- Clean Melody: two notes, Melody Match 100%; MIDI 48 and 55, each lasting 0.975 s.
- Basic Pitch's three first-note fragments total 0.976 s, nearly exactly the clean sustain duration.
- Diagnosis: Basic Pitch preserves the audible sustain envelope but invents internal note boundaries. Those fragments can sound performance-like while being symbolically wrong.

### Repeated attacks: `8e293461-1adb-49f1-8aeb-e2d03863545d`

- Analysis: `0cff87f0-6126-4468-9cc7-6533e09bcac9`.
- Basic Pitch: nine notes, Melody Match 58.1%, maximum polyphony two, with 0.487 s of overlap and unsupported high pitches 75 and 79.
- Clean Melody: five monophonic notes, Melody Match 88.1%.
- Clean repeated-note boundaries at 1.335 s and 1.904 s align with onset peaks 0.521 and 0.578 and RMS dips, while Basic Pitch misses one repeat and adds harmonic layers.
- Diagnosis: Basic Pitch duty cycle closely matches recording activity, but Clean Melody represents repeated attacks more correctly. Harmonic overlap may add vocal-like coloration without adding valid melody information.

### Stepwise harmonic layer: `48852fa3-310f-4788-a95e-ac3b16da9a40`

- Analysis: `0f21a8d1-b107-4f86-9511-860ee9dedcb8`.
- Basic Pitch: nine notes, Melody Match 60.5%, maximum polyphony three, 1.070 s total overlap; correct lower contour plus upper notes `[78, 76, 80, 77]`.
- Clean Melody: five notes, Melody Match 99.0%, exact contour `[54, 52, 51, 49, 47]`.
- All upper events lack supporting pYIN evidence and sit roughly 24 to 29 semitones over the sung track.
- Diagnosis: the valid lower contour is present, but additional harmonics make Basic Pitch timbrally fuller and symbolically polyphonic. They must not enter Clean Melody.

### Earlier transition candidates: `3593e351-de1b-4b63-abe4-2ca5f541798b`

- Analysis: `38953ffe-1edd-4d64-b593-31b06870b0dd`.
- Basic Pitch: nine notes, Melody Match 68.7%; contains the correct `[48, 52, 55, 60]` contour plus pickup/drift fragments and simultaneous MIDI 72.
- Clean Melody: four notes, Melody Match 99.2%, exact contour.
- Basic Pitch places the last three principal transitions 58, 149, and 103 ms earlier; nearby source onset strengths are 0.746 and 0.396.
- Diagnosis: Basic Pitch offers potentially useful onset timing, but also emits an unsupported simultaneous octave. Timing evidence is useful; raw pitches are not.

### Sparse uncertain attack: `1b0d0f51-4c06-41e1-a252-40b8dd1ebd08`

- Analysis: `3d7ca1c2-549d-4500-88d8-6e8a6ac4ed56`.
- Basic Pitch: three notes, Melody Match 32.3%, including overlapping MIDI 59 and 78.
- Clean Melody: no notes and Melody Match 0%.
- Original evidence: a strong 0.830 onset exists near 0.964 s, but pYIN probability remains at or below 0.15 and does not support Basic Pitch's exact pitches.
- Diagnosis: Basic Pitch usefully signals that an attack may exist, but it does not provide trustworthy pitch identity. This should remain an uncertain diagnostic, not become output.

## Findings

Basic Pitch sometimes sounds more similar for four concrete reasons:

1. It preserves more attack candidates and event density in rapid phrases.
2. Its short gaps and fragmented events follow the original activity envelope and phrasing.
3. A correct principal contour often remains audible underneath extra events.
4. Most overlapping layers are octave/harmonic-related and may perceptually fuse with the fundamental instead of sounding fully independent.

The same mechanisms explain its lower symbolic score: excess boundaries, harmonic layers, octave events, and polyphony are invalid for one clean melody line.

## Recommendation

Keep Basic Pitch diagnostic-only in the current product pipeline. Treat it as a candidate secondary evidence source for a future explicitly scoped experiment, not as output and not as a replacement for pYIN.

Potentially useful evidence is limited to attack timing, event-density warnings, sustain coverage, and earlier transition hypotheses. Any future experiment must reduce Basic Pitch to confidence/provenance signals, enforce strict monophony, and reject unsupported octave/harmonic partners.

Useful insight can improve pYIN + Cleaner without a hybrid pipeline: evaluate onset-aligned boundary timing, locally plausible transient pitch candidates, phrase activity coverage, and explicit sustain-versus-repeat evidence using the pYIN/onset/RMS data already persisted. Do not import raw Basic Pitch notes to obtain these benefits.

This investigation does not authorize a hybrid implementation and does not start POC #3.
