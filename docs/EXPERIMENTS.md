# Meaningful Experiments

### Experiment: Initial cleaner default promotion

**Hypothesis:** Lower pYIN confidence acceptance and a longer minimum note duration would reduce false insertions without increasing omissions.

**Dataset:** 17 persisted recordings across stepwise, repeated, and jumps.

**Change:** `voiced_probability_threshold` `0.65` to `0.60`; `minimum_note_duration_seconds` `0.12` to `0.165`.

**Before:** Average 69.69%, median 82.20%, extra notes 8, missing notes 10.

**After:** Average 72.75%, median 84.00%, extra notes 4, missing notes 10.

**Conclusion:** Promoted both defaults. Later category expansion showed the longer global minimum needed adaptive support for legitimate fast notes, not a global rollback.

### Experiment: First complete Guided Validation

**Hypothesis:** The promoted cleaner would preserve ordinary melodies across eight required categories.

**Dataset:** 32 persisted recordings, including three takes for every previously missing category.

**Change:** No cleaner change; formal gate run.

**Before:** No complete eight-category gate.

**After:** FAIL. Conservative average 82.34%, median 85.15%; Fast 55.40%, Sustained 69.30%, five likely cleaner failures.

**Conclusion:** Overall quality was strong, but common Fast and Sustained segmentation failures blocked progression. One apparent Repeated failure was later proven to be a Triad Leap associated with the wrong reference.

### Experiment: Static threshold refinement

**Hypothesis:** Reducing the minimum note duration and increasing pitch tolerance could recover Fast notes and prevent Sustained splits.

**Dataset:** Same persisted 32 recordings; human-performance mismatches excluded from conservative comparison.

**Change:** Focused sweeps around minimum duration `0.08-0.14` and pitch tolerance `0.60-0.90`.

**Before:** Corrected baseline average 84.20%, median 86.75%, Fast 55.40%, Sustained 69.30%, extra 7, missing 12.

**After:** Promising static pairs improved aggregate and weak categories but caused individual regressions up to 17.1 points in Jumps and 11.6 in Direction. A `0.08` minimum raised extra notes to 27.

**Conclusion:** Rejected all static candidates. One global threshold could not safely represent both rapid notes and sustained intonation drift.

### Experiment: Adaptive cleaner v2

**Hypothesis:** Short notes supported at both boundaries can be preserved while isolated fragments remain filtered; continuous no-onset semitone drift can be consolidated without wider global tolerance.

**Dataset:** Same 32 persisted recordings and conservative classification policy.

**Change:** Evidence-supported short-note acceptance, coherent rapid-phrase filtering, and targeted sustained-drift consolidation. Corrected the proven Repeated Three/Triad Leap association append-only.

**Before:** Conservative average 82.34%, median 85.15%, Fast 55.40%, Sustained 69.30%, Repeated 75.28%, extra 7, missing 13, five likely cleaner failures.

**After:** Conservative average 88.55%, median 89.65%, Fast 71.87%, Sustained 93.43%, Repeated 82.32%, extra 2, missing 7, one likely cleaner failure. Five recordings improved, 23 were unchanged, and none regressed against the corrected baseline.

**Conclusion:** Promoted as `melody-cleaner/2`. Persisted passing session `e8e21241-0225-4f35-a04b-c28cbfb10c76` and batch experiment `64a563b5-23f3-48c8-a9b2-b9a465ce6c88`.

### Experiment: POC #2 symbolic harmonization baseline

**Hypothesis:** Duration-weighted key inference and deterministic triad scoring can generate three explainable harmony options around the locked Clean Melody without changing any melody note.

**Dataset:** Nine deterministic musical fixtures across all 12 transpositions, including an adversarial ambiguous tritone, plus the 32-recording POC #1 batch snapshot. Thirty persisted Clean Melodies contained at least two notes and were eligible; two obvious POC #1 human-performance mismatches remained visible but were ineligible.

**Initial change:** One safe chord region per available melody onset, greedy chord selection, and three style biases.

**Initial result:** Unit execution first exposed and fixed an invalid strict pairwise zip. The first working evaluator passed synthetic checks but changed chords on fast passing notes too frequently. Limiting short melodies to four evenly spaced note-safe chord regions improved harmonic usefulness, then exposed two persisted chromatic melodies below individual fit thresholds. Removing forced opening chords improved fit but collapsed option diversity on common melodies.

**Final change:** Use a bounded beam search to select three distinct style-aware paths with musical transition scoring, require tonic closure in the cadential option, and add narrowly scoped chromatic triads only for pitch classes present in the locked melody but outside the inferred scale. Adversarial review then identified an absolute-pitch tie-break that broke transposition invariance on ambiguous melodies; the tie-break was made relative to the first timed note, input-order independence and ambiguous-key tests were added, fixed expected major/minor key and cadence properties made the gate less self-referential, and code/source hashes were added to the artifact.

**After:** PASS. Synthetic 108/108, average chord-tone coverage 91.08%, minimum 66.70%, average compatibility 96.11%, minimum 90.00%. Persisted eligible recordings 30/30, average chord-tone coverage 88.58%, minimum 63.00%, average compatibility 94.26%, minimum 77.90%. Exact melody equality, determinism, valid timelines, option diversity, fixed key/function expectations, tonic closure, and transposition invariance all passed. The full backend suite passed 54 tests; frontend lint and production build passed.

**Conclusion:** Promoted as `symbolic-harmonizer/1`. Persisted closure artifact: `data/evaluation-runs/harmony-evaluation-runs/poc2-closure-2026-09-14.json`.

### Experiment: POC #1.1 monophonic playback rendering

**Hypothesis:** The perceived extra voices and roughness come primarily from per-note browser oscillator retriggers and envelope valleys, not polyphony in the promoted Clean Melody data.

**Dataset:** All 32 persisted POC #1 recordings, with focused inspection of repeated, fast, and sustained examples and direct comparison controls available from every persisted evaluation.

**Before:** Every note created a separate sine oscillator with a 15 ms attack and up to 40 ms release. Contiguous notes repeatedly fell toward silence and restarted at an unrelated oscillator phase. The frontend did not validate overlaps or duplicates before scheduling.

**Change:** Keep the original renderer as A. Add B as one triangle oscillator across the whole monophonic line, frequency changes at existing note boundaries, playback-only bridging for gaps up to 30 ms, softer 8 ms attacks and 20 ms releases around real gaps, and shallow repeated-note articulation. Add matching frontend/backend timeline diagnostics and reject invalid clean MIDI timelines. Do not change cleaner logic, note identities, timing, or MIDI events.

**After:** Frontend scheduler tests pass for monophony, overlap and duplicate detection, near-zero and isolated-short-note diagnostics, tiny-gap smoothing, repeated-note articulation, and identity preservation. Full backend suite passes 60 tests; frontend tests, lint, and production build pass. Persisted rerun `ee7d8eef-0394-4aad-933e-e35381d3076d` remains PASS with batch `f775a959-00df-4c0d-9d60-3042c6d25359`; detected notes, aggregate metrics, and category metrics are exactly equal to promoted batch `64a563b5-23f3-48c8-a9b2-b9a465ce6c88`.

**Conclusion:** Playback rendering was the actionable cause. Preserve the locked Clean Melody and MIDI, promote the single-voice browser renderer for listening, and retain direct comparison for subjective confirmation. Basic Pitch's intentionally polyphonic diagnostic output remains separate and unchanged.

### Investigation: Basic Pitch perceptual similarity

**Question:** Why can Basic Pitch sound closer to the original hum while scoring worse symbolically?

**Dataset:** The 32 recordings and linked analyses in promoted POC #1 batch `64a563b5-23f3-48c8-a9b2-b9a465ce6c88`, using normalized audio activity, pYIN confidence/onset/RMS frames, persisted Basic Pitch events, and promoted cleaner-v2 notes.

**Result:** Basic Pitch emitted 267 notes versus 145 clean notes and was polyphonic in 24 recordings, with 89 overlapping pairs. Its mean Melody Match was 57.94% versus 81.48% clean. However, its 59.5% mean duty cycle was closer to the recording activity envelope on 18/32 recordings, 75.5% of clean onsets had nearby Basic Pitch boundaries, and the Fast category favored Basic Pitch 77.5% to 71.9%. The benefit came from high-recall attacks, event density, sustain coverage, shorter gaps, and occasionally earlier transitions. The cost was low boundary precision, 118 extra notes, sustain fragmentation, and predominantly harmonic/octave polyphony.

**Conclusion:** Keep Basic Pitch diagnostic-only now. Consider it a secondary attack/activity signal only in a future separately scoped experiment. The current cleaner can first test the same insight using already persisted pYIN/onset/RMS evidence without importing Basic Pitch notes. Full per-recording evidence: `docs/BASIC_PITCH_INVESTIGATION.md`.

### Experiment: POC #1.2 onset-backed timing fidelity

**Hypothesis:** A confirmed pYIN pitch can safely start at a nearby attack supported by the existing onset-plus-RMS-dip rule, improving phrase coverage without lowering pitch confidence or importing Basic Pitch notes.

**Dataset:** The exact 32 analyses from promoted batch `64a563b5-23f3-48c8-a9b2-b9a465ce6c88`; the same four proven human-performance mismatches were excluded only from the conservative summary.

**Initial result:** Unrestricted attack backtracking improved mean activity recall from 63.09% to 66.84% and mean onset delay from 22.8 ms to 4.8 ms, but a later short-note filter removed one correct fast event and permissive onset retention admitted isolated and semitone-transition artifacts. The initial candidate was rejected.

**Refinement:** Preserve attack-supported short notes only near phrase context; reject isolated short attacks and monotonic semitone bridges; fold a short semitone attack-drift prefix into a much longer following note. Correct the timeline validator so an exact 1 ms duration tolerance is not defeated by binary floating-point noise.

**After:** Full average Melody Match 81.48% to 81.81%, median unchanged at 87.70%, missing notes 15 to 14, extra notes unchanged at 5, substitutions unchanged at 31. Conservative average 88.55% to 88.92%, median unchanged at 89.65%, missing notes 7 to 6. Fast average 71.87% to 75.87%. Mean activity recall 63.09% to 67.05%, mean activity precision 68.43% to 69.40%, and mean onset delay 22.8 ms to 4.1 ms. The only note-count change was one intended `quick_steps` recovery in `053be030-559b-4c14-b6fc-b56bf1fc3ed0`.

**Conclusion:** Listening gate FAIL. The candidate sounds bad on the latest persisted fast repro and must not be promoted. Cleaner v2 remains production. The aggregate improvement did not capture the audible confidence-created holes that remained after partial onset backtracking.

### Experiment: Focused coherent fast-phrase boundaries

**Hypothesis:** In a coherent rapid run, stable pYIN frames should determine pitch identity while continuous RMS plus onset evidence determines note boundaries. This can repair confidence-created holes without changing slow, sustained, repeated, or isolated transitions.

**Priority repro:** `c688e5f0-3d03-4ca2-b192-1cec0ad8d854`, the most recently created persisted Quick Steps recording. No newer listening-session recording was stored.

**Evidence:** All six stable pitch identities are present, but confidence gating clips them into 116-232 ms centers separated by 139-209 ms gaps. Onset evidence exists at every intended transition. Consolidation does not modify the six-note sequence. The smoothed renderer bridges only 30 ms and therefore accurately exposes the cleaner holes.

**Rejected broad change:** Repairing any isolated active gap changed 10 recordings and regressed one duration and one other fast recording. It was rejected.

**Focused change:** Require at least two consecutive different-pitch rapid transitions, gaps no longer than 230 ms, onset support, and median gap RMS at least 25% of local peak. Use onset locations as boundaries without changing pitch identities or note count.

**After:** Only the priority repro changes on the 32-recording snapshot. Its score improves from 98.7% to 99.2%; full average 81.48% to 81.50%; median remains 87.70%. No recording regresses, no note identity/count changes, and no timeline issue appears.

**Conclusion:** Evidence supports a direct listening trial as `C · Fast Phrase Fix`, not promotion. Broader fast quality remains blocked because `c9fb60dd...` and `053be030...` lack reliable pYIN pitch evidence for some notes. Full report: `docs/FAST_MELODY_INVESTIGATION.md`.

### Experiment: POC #1.6.2 HumTrans human audit

**Question:** Do evaluation alignment and the proposed timing-aware metrics correspond to human-perceived melody quality on the deterministic HumTrans VALID audit set?

**Dataset:** The 20-case deterministic VALID-only audit set, balanced across female/male recordings, all ten speaker groups, and fast, slow, repeated, large-jump, and sustained focuses. No TRAIN or TEST assets were used.

**Change:** None. The reviewer independently judged reference alignment and pYIN/CREPE synthesized melodies; no extractor, Cleaner, scoring rule, or production output changed.

**After:** Alignment was judged good in 16/20 cases and unsure in 4/20, with no early, late, or clearly wrong judgment. All three reviewed shifts at or near +750 ms were judged good. Both pYIN and CREPE were judged `BAD` in all 20 cases. The correlation endpoint completed but every Spearman result was undefined because the human melody ratings had zero variance.

**Conclusion:** INSUFFICIENT EVIDENCE to promote aligned onset metrics, timing-tolerant identity metrics, pYIN, or CREPE as a human-validated tuning gate. Alignment remains evaluation-only; production remains pYIN + Cleaner v2. Full evidence: `docs/POC_1_6_2_HUMTRANS_HUMAN_AUDIT.md`.
