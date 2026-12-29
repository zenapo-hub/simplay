# Hum-to-melody releases

**Current: `hum-melody-crepe/5` (2026-12-02).** The parallel review fixed an unsupported reattack after pitch relabeling and added bounded reuse of identical current-model extraction results. The release history and limitations follow.

The initial `/hum-song/transcribe` release used `hum-melody-crepe/1`: pretrained full CREPE with Viterbi pitch tracking, confidence and noise gating, and stable pitch segmentation. Strong energy dips can preserve repeated attacks. This replaces the public pYIN path; it does not retrain the experimental model or require user examples.

The browser plays the resulting notes through local sampled piano assets. Original playback remains available for comparison. “Use my last recording” retrieves and reprocesses saved audio. Recordings are persisted through a Docker bind mount; preexisting container recordings were backed up and copied without overwriting conflicting files.

## Validation

- 26 targeted backend tests passed, including real audio upload, saved-recording retrieval, quiet sustained notes, vibrato, repeated attacks, and long-note stability.
- 16 frontend tests passed; TypeScript and targeted ESLint checks passed.
- Seven synthetic profiles contain 37 known reference notes. Both old pYIN and the new path matched all 37 pitches/onsets within 100 ms with no extra notes. Profiles cover detached notes, repeated attacks, vibrato, noise, soft attacks, mixed articulation, and a sustained control. This is a regression check, not evidence of superiority on real humming.
- Five saved real recordings processed successfully with nonoverlapping notes. The user's 5.28-second clip retains 3.20 seconds of notes, compared with 1.51 seconds in the previous saved output. Spectral and periodicity inspection previously supported the recovered low fundamentals. These recordings have no verified note annotations, so increased coverage is not an accuracy score.
- Full comparison details: `data/local-tests/hum-melody-release-v1/results.json`.

## Limits

This is a single-voice humming path, limited to 60 seconds. It does not recover recorded polyphonic chords. Smooth slides may still become discrete notes; subtle repeated attacks may be missed. Processing is slower than pYIN: approximately 7–14 seconds per synthetic clip and 9–18 seconds for the saved recordings in this run. Hardware and cold startup affect latency.

The saved backend `melody.wav` is a diagnostic sine rendering; the user-facing instrument is the sampled piano. Improved coverage and passing tests do not establish that every real melody sounds correct. Browser listening quality has not been independently verified in this environment.

## Stability update: hum-melody-crepe/2

The current route adds conservative continuity across confidence dips up to 30 ms. A gap must retain pitch and energy, and must not be near an acoustic attack. Pauses, unknown pitch, larger gaps, and clear pitch changes remain separated. See [the frozen 18-recording comparison](../data/local-tests/hum-confidence-bridge-v1/REPORT.md).

The improvement is small: validation ordered pitch-class F1 increases from 74.619% to 74.877%; onset/pitch F1 is unchanged. One development recording loses a pitch-class match, so this is not a universal win. All 27 targeted backend tests pass, including a regression that failed before the fix. The preferred saved hum has exactly the same notes and timestamps when both decoders use its saved pitch frames. This change does not resolve annotation discrepancies or speed up pitch inference.

## Pitch update: hum-melody-crepe/3

Stable-frame pitch support can override a phrase's average by one semitone when evidence is strong. This addresses passing pitches in glides being rendered as sustained notes, without assuming a scale or altering note boundaries. The newer saved 4.56-second recording changes its last note from B-flat2 to B2; the original preferred short hum is unchanged in the paired cached-frame check. A glide near 3.3 seconds remains ambiguous and uncorrected.

All 28 targeted backend tests passed on the frozen candidate. In the paired 18-recording evaluation, validation absolute ordered pitch F1 rises from 51.715% to 52.300%, with one recording regressing on pitch-class sequence agreement. This is a modest aggregate improvement with known tradeoffs, not a guarantee of correct intended notes. See [the acoustic audit and comparison](../data/local-tests/off-key-audit-v1/REPORT.md).

## Repeatability update: hum-melody-crepe/4 — 2026-12-02

The Viterbi extractor now uses deterministic pitch-bin centers. The installed torchcrepe 0.0.24 decoder adds random frequency dither after selecting its bins; discarding that dither prevents it from changing downstream note decisions between runs. No process-wide random seeds are reset, and weighted-argmax behavior is unchanged. The extractor version includes `-bin-centers`; saved request settings record this policy.

The actual-model repeatability regression failed before the change and passed after it. All 34 targeted backend tests passed. Full-model consecutive runs on both saved user recordings also produced identical pitch traces and notes (8 and 16 notes). This validates consistency in the tested environment, not universal cross-hardware bitwise equivalence or improved intended-note accuracy.

Basic Pitch 0.4.0 was compared with frozen v3 outputs on the same 18 reference recordings, with source hashes verified. Monophonic Basic Pitch scored 68.2% average pitch-class sequence F1 versus the cached CREPE baseline’s 76.6%; CREPE won on 16 of 18 clips. Basic Pitch remains an offline comparison, not the app default. The complete v4 reference rerun was curtailed because of machine contention; v3 scores must not be presented as a full v4 accuracy benchmark. See [the report and audio comparisons](../data/local-tests/repeatable-model-comparison-v1/REPORT.md).

The fresh-process checks also passed for both saved hums: all pitch frames and notes match across three full-model runs each. Piano comparisons for v4 and Basic Pitch are included in the report.

## Parallel audit and integration: hum-melody-crepe/5 — 2026-12-02

Three agents independently examined pitch accuracy, reference quality, and performance. The production change removes a zero-gap boundary when pitch relabeling makes adjacent segments identical, unless there is an explicit onset or an acoustic attack cue within 20 ms. On the newer recording, the artificial B2 reattack at 4.08 seconds is removed, while the supported repeated D3 attack at 3.0247 seconds stays. No selected pitches are changed. A real attack missed by the acoustic detector remains a limitation.

Repeated identical audio now uses a process-local cache of up to four entries and 8 MiB of serialized results. Keys cover the copied sample bytes, dtype/shape, sample rate, model version, decoder policy, and extractor configuration. Hits reconstruct fresh objects; callers cannot mutate cached data. Cache operations and inference share a lock. Each HTTP request still receives a new ID and full source bundle. No older saved transcription is reused. Restarts clear the cache, and first-time recordings still require inference.

Both regressions failed before their respective fixes. All 40 targeted backend tests now pass, including real-model cache invalidation, isolation/eviction, separate request persistence, repeated attacks, and true gaps. Cached replay across 18 reference recordings and both user recordings changed only the newer user's unsupported boundary; pitch/time coverage and every explicit onset were preserved. The fresh live v5 result has 15 notes, preserving the v4 pitch/time coverage and supported attacks. Two identical live requests took 15.84 seconds then 0.24 seconds end-to-end, returning identical melodies with distinct persisted bundles. This is one observed cold/repeated pair, not a general latency guarantee.

The reference audit independently corroborates octave-scale audio/reference discrepancies in 9 of 18 clips. None of the 18 is independently certified for strict timing-based promotion decisions. These remain descriptive comparisons; no labels were corrected. The pitch near 3.3 seconds remains ambiguous between adjacent semitones. The Basic Pitch comparison also has an adapter caveat: its short high-note events can be exposed by the strongest-event adapter without CREPE's 80 ms duration floor. It is not an exhaustive evaluation of that model.

Evidence: [integration summary](../data/local-tests/parallel-integration-v1/summary.json), [updated piano](../data/local-tests/parallel-integration-v1/updated-piano.wav), [pitch findings](../data/local-tests/parallel-pitch-audit-v1/findings.json), [reference audit](../data/local-tests/parallel-reference-audit-v1/REPORT.md), [cache design](../data/local-tests/parallel-performance-audit-v1/design.json).

## Offline uncertainty/context experiment — 2026-12-02

Three agents independently assessed acoustic uncertainty, generated musical-context auditions, and validated the artifacts. Production remains v5. Only the newer recording’s 3.29–3.46-second note qualifies for bounded auditions: unchanged C-sharp3, D3, and D-sharp3. No deletion/trim was generated because it would discard 170 ms of voiced coverage and possible attack evidence.

The context heuristic prefers D because E–D–C has balanced steps and D appeared recently. This is an explicit midpoint/smoothness preference, not an acoustic likelihood or proof of intention. The short acoustic core modestly favors D-sharp but is near the rounding boundary and too short to establish intent. No automatic correction or key inference is promoted.

All three artifacts preserve 15 notes, all timestamps/velocities/boundaries, 14 unaffected notes, and the supported D3 repeated attack. The rendered candidate WAVs are bit-identical to baseline outside the target interval; the unchanged render matches the prior live v5 piano exactly. WAV and MIDI auditions are exported. Numeric safety checks on 57 fixed contours protect 49 clear chromatic targets and abstain on pure glides, but two midpoint controls miss an adjacent candidate. Real flags cover 14/15 newer notes and 6/8 original notes, so the rule is over-conservative and uncalibrated; these are not error counts.

Artifacts: [D audition](../data/local-tests/uncertain-melody-v1/d3-piano.wav), [D-sharp audition](../data/local-tests/uncertain-melody-v1/dsharp3-piano.wav), [unchanged](../data/local-tests/uncertain-melody-v1/unchanged-piano.wav), [summary](../data/local-tests/uncertain-melody-v1/summary.json), [independent validation](../data/local-tests/uncertain-melody-v1/validation/REPORT.md).
