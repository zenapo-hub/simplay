# POC Status

Last updated: 2026-09-22

## Current Phase

**POC #1.2: FAILED; FAST-MELODY PRODUCT BLOCKER OPEN**

POC #1 and POC #2 remain passed for their prior gates, but fast-note fidelity is an open POC #1 product blocker. Cleaner v2 remains locked. The rejected timing candidate must not be promoted. POC #3 has not started.

## POC #1.7 Learned Hum-to-Melody Transcription

**In progress; `melody-transcriber/1` is a benchmark-only candidate.**

- The candidate uses log-mel Conv1d + bidirectional GRU frame predictions with a separate onset head and deterministic monophonic decoding.
- TRAIN-only global alignment metadata is complete: 13,080/13,080 usable records, no ambiguous or failed records, and a deterministic no-write rerun. F02 and M02 have a documented search-boundary cluster that remains represented in training and future reporting.
- Checkpoint persistence, TEST guards, reference-independent inference, and an initial 32-TRAIN / 8-VALID smoke run are complete.
- No baseline comparison, full VALID result, runtime conclusion, human listening gate, extractor promotion, or production change has occurred.
- Full plan and reproducibility details: `docs/POC_1_7_LEARNED_MELODY_TRANSCRIPTION.md`.

## POC #1.6.2 Human Audit

**Complete; INSUFFICIENT EVIDENCE for metric promotion.**

- All 20 deterministic VALID audit cases have persisted independent judgments; no TRAIN or TEST asset was accessed.
- Alignment was judged good in 16 cases and unsure in four; none was judged early, late, or clearly wrong. All three cases with a +700 ms or +750 ms reference shift were judged good.
- pYIN and CREPE were both judged `BAD` for every case. This establishes broad perceptual inadequacy of the current benchmark outputs but does not distinguish the pipelines.
- Every planned human-versus-metric Spearman correlation is undefined because the ratings have zero variance. Evaluation alignment and timing-tolerant identity measures remain diagnostics, not primary tuning gates.
- Production remains pYIN + Cleaner v2. The existing POC #1.6 recommendation permits only narrow, reference-independent TRAIN/VALID experiments; no extractor or Cleaner promotion follows from this audit.
- Full evidence: `docs/POC_1_6_2_HUMTRANS_HUMAN_AUDIT.md`.

## POC #1.2 Timing and Phrase Fidelity

**Listening gate failed. Cleaner v2 remains production.**

- Candidate artifact: `b3db8f3c-380d-4aed-865e-c2850918dd76`, evaluated on the exact 32-recording promoted POC #1 snapshot.
- The candidate backtracks a confirmed pitch only to a nearby pYIN onset that also passes the existing RMS-dip attack rule. It never accepts the low-confidence pitch value itself.
- Short attack-supported notes must remain near phrase context. Isolated attacks are rejected, monotonic semitone bridges are rejected, and short semitone attack drift is folded into the following sustained note.
- Full average Melody Match improved from 81.48% to 81.81%; median remained 87.70%. Extra notes remained 5, missing notes improved from 15 to 14, and substitutions remained 31.
- Conservative average improved from 88.55% to 88.92%; median remained 89.65%. Extra notes remained 2, missing notes improved from 7 to 6, and substitutions remained 25.
- Fast-category average improved from 71.87% to 75.87%. The known `053be030-559b-4c14-b6fc-b56bf1fc3ed0` failure recovered one intended event and improved from 45.8% to 57.4%.
- Mean acoustic-activity recall improved from 63.09% to 67.05%; mean note/activity precision improved from 68.43% to 69.40%; mean onset delay fell from 22.8 ms to 4.1 ms.
- No overlap, polyphony, duplicate-simultaneous-note, near-zero-note, or invalid-duration failures remain under the corrected 1 ms validator tolerance.
- Evaluation Mode provides `A · Current Smoothed` versus `B · Timing Improved` through the same monophonic renderer, plus Original and Basic Pitch context. Historical frames are evaluated without modifying stored runs.
- The listening test found that `B · Timing Improved` sounds bad on the latest persisted fast repro. This overrides its aggregate metric improvement; the candidate is rejected.
- Priority repro: `c688e5f0-3d03-4ca2-b192-1cec0ad8d854`. No newer recording was persisted during the listening session.
- Exact trace and focused follow-up evidence: `docs/FAST_MELODY_INVESTIGATION.md`.
- A separate focused fast-phrase candidate changes only the priority repro in the 32-recording snapshot, preserves all pitch identities and note counts, and has zero automated regressions. It is available as `C · Fast Phrase Fix` for listening but is not promoted.
- Fast-note fidelity remains open because two other Quick Steps recordings already lack reliable stable pitch evidence for some intended notes. Cleaner boundary repair cannot safely invent those pitches.

## POC #1.1 Clean Melody Playback Quality

**Implementation complete; direct comparison listening available.**

- Root cause: browser rendering, not overlapping Clean Melody data. The previous renderer created one sine oscillator per note and applied a 15 ms attack plus up to 40 ms release at every boundary. Contiguous notes therefore had a pronounced amplitude valley and oscillator phase reset that sounded mechanical or voice-like.
- Persisted Clean Melody timelines contain no overlapping notes, simultaneous duplicate notes, non-positive notes, or sub-5 ms artifacts. Basic Pitch remains intentionally polyphonic and is not the Clean Melody source.
- The smoothed renderer uses one triangle oscillator for the entire melody, changes frequency at note boundaries, bridges gaps up to 30 ms in playback only, uses an 8 ms attack and 20 ms release around real silence, and softly articulates repeated same-pitch notes without adding notes.
- Evaluation history and the main recording flow expose Original, `A · Basic Pitch`, `B · Clean Melody`, and `C · Smoothed Clean`; B and C use the exact same note data.
- Clean Melody MIDI note data and encoding behavior are unchanged. New boundary validation rejects overlap, duplicate simultaneous notes, inconsistent durations, and zero/near-zero notes before clean MIDI encoding; very short isolated notes are reported as ghost-note candidates without being rewritten automatically.
- POC #1 rerun session: `ee7d8eef-0394-4aad-933e-e35381d3076d`.
- POC #1 rerun batch: `f775a959-00df-4c0d-9d60-3042c6d25359`.
- Exact comparison with promoted batch `64a563b5-23f3-48c8-a9b2-b9a465ce6c88`: detected notes identical, aggregate metrics identical, category metrics identical.
- Automated status: PASS. Final subjective timbre preference remains available through direct comparison rather than being inferred from transcription metrics.

## Basic Pitch Perceptual Investigation

**Complete; no pipeline change.** Detailed evidence is in `docs/BASIC_PITCH_INVESTIGATION.md`.

- Basic Pitch can sound closer because its high-recall event boundaries, shorter gaps, and broader activity envelope preserve performance timing and phrasing.
- Its advantage is partly real timing information and partly octave/harmonic overlap or sustain fragmentation that perceptually fuses but is not a correct monophonic melody.
- Basic Pitch remains diagnostic-only. It is a candidate secondary source for attack and activity evidence in a separately gated future experiment; it must not replace pYIN or supply raw output notes.
- Evaluation Mode now supports rapid Original / Basic Pitch / Clean Melody / Smoothed Clean comparison on persisted runs.
- No cleaner, extractor, evaluator, MIDI, harmony, or POC gate changed. POC #3 remains unstarted.

## Latest POC #2 Validation

- Artifact: `data/evaluation-runs/harmony-evaluation-runs/poc2-closure-2026-09-14.json`
- Harmonizer: `symbolic-harmonizer/1`
- Synthetic evaluator: `poc2-harmony-v1`
- Synthetic cases: 108/108 passed across nine fixtures and all 12 transpositions
- Synthetic average chord-tone coverage: 91.08%; minimum case: 66.70%
- Synthetic average compatibility: 96.11%; minimum case: 90.00%
- Persisted Clean Melodies: 30/30 eligible recordings passed from POC #1 batch `64a563b5-23f3-48c8-a9b2-b9a465ce6c88`
- Persisted average chord-tone coverage: 88.58%; minimum recording: 63.00%
- Persisted average compatibility: 94.26%; minimum recording: 77.90%
- Two POC #1 recordings with fewer than two Clean Melody notes were recorded as ineligible rather than fabricated into harmonizations.
- Locked-melody equality, determinism, timeline validity, three-option diversity, fixed key/function expectations, tonic closure, and transposition invariance all passed.
- The closure artifact records SHA-256 hashes for harmonizer code, evaluator code, and the source POC #1 batch.

## Latest Validation

- Session: `ee7d8eef-0394-4aad-933e-e35381d3076d`
- Batch experiment: `f775a959-00df-4c0d-9d60-3042c6d25359`
- Cleaner: `melody-cleaner/2`
- Total recordings: 32
- Conservative recordings: 28
- Conservative average: 88.55%
- Conservative median: 89.65%
- Extra notes: 2
- Missing notes: 7
- Substitutions: 25
- Likely human-performance mismatches: 4
- Likely cleaner failures: 1

| Category | Conservative average |
| --- | ---: |
| direction | 85.07% |
| duration | 90.27% |
| fast | 71.87% |
| jumps | 91.22% |
| repeated | 82.32% |
| returning | 98.87% |
| stepwise | 93.32% |
| sustained | 93.43% |

## POC #2 Scope and Gate

The smallest useful Harmonization POC accepts the locked Clean Melody notes and returns three deterministic, explainable chord-progression options. Harmony is a separate sidecar: it may inspect melody pitch and timing but must never alter a melody note. POC #2 excludes arrangement, drums, bass, producer chat, and all POC #3 work.

POC #2 passes only when a persisted validation run over deterministic major, minor, modal/ambiguous, adversarial ambiguous-key, repeated-note, sustained-note, rest, passing-tone, and chromatic fixtures plus all 12 transpositions demonstrates:

- 100% source-melody field equality before and after harmonization.
- 100% deterministic ordered output across repeated runs.
- 100% valid, gap-free, non-overlapping chord timelines over the melody span.
- At least three distinct progression options for every eligible melody with at least two notes.
- At least 70% duration-weighted chord-tone coverage on average and at least 55% on every fixture.
- At least 90% duration-weighted harmonic compatibility on average and at least 75% on every fixture; compatibility counts chord tones plus diatonic non-chord tones and rejects semitone clashes.
- At least one tonic-ending option for every fixture where a supported key can be inferred.
- 100% transposition invariance for chord roots, qualities, boundaries, and scores.
- Fixed expected key and authentic-cadence functions for unambiguous major and minor fixtures.

Any melody mutation, nondeterminism, invalid timeline, or regression in the locked POC #1 tests is an automatic failure.

## Current Blocker

Fast-note fidelity is an unresolved POC #1 product blocker. The rejected timing candidate stays unpromoted. POC #2 remains passed for the locked cleaner-v2 input and POC #3 remains unstarted.

## Next Objective

Listen to `C · Fast Phrase Fix` against Original, A, and rejected B on `c688e5f0...`. Even if C passes that repro, collect additional natural fast recordings before closing the blocker. Do not begin POC #3.

## Promoted Cleaner State

- pYIN remains the primary pitch extractor; Basic Pitch remains diagnostic only.
- `voiced_probability_threshold`: `0.65` to `0.60`.
- `minimum_note_duration_seconds`: `0.12` to `0.165` globally.
- Cleaner v2 keeps the global minimum and adaptively preserves stable short notes only with evidence at both boundaries and coherent rapid-phrase context.
- Cleaner v2 consolidates supported continuous semitone drift without widening global pitch tolerance.

## Promoted Harmonizer State

- `symbolic-harmonizer/1` consumes the exact locked Clean Melody notes through a separate `/harmonize` boundary.
- Duration-weighted major/minor key inference remains deterministic and exposes alternative key candidates.
- Harmony uses explainable triads, including narrowly added chromatic support when the actual locked melody falls outside the inferred scale.
- At most four note-safe chord regions prevent fast passing notes from forcing a chord change on every onset.
- Three independently scored options include chord labels, Roman numerals, fit metrics, explanations, combined browser playback, and separate harmony MIDI.
- Source melody fields and ordering are copied unchanged into the response and are never rewritten by harmony generation.
