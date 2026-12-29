# Decisions

## Melody Ownership

The user's melody is the primary musical source. Cleaning may remove extraction artifacts, but later systems must build around the melody rather than casually rewrite it.

## Primary Pitch Extraction

pYIN is the primary extractor because humming is monophonic and raw fractional pitch, voicing probability, onset strength, and RMS provide inspectable evidence. Basic Pitch remains diagnostic only. Add another extractor only if persisted evidence demonstrates that pYIN is the blocker.

## Reproducible Evaluation

Evaluation recordings, normalized audio, raw analyses, evaluations, validation sessions, and batch experiments are persisted locally and append-only. This allows identical raw evidence to be replayed across cleaner versions.

## Re-clean vs Re-transcribe

Re-clean reuses persisted raw pYIN/onset/RMS frames and changes only cleaner/evaluator behavior. Re-transcribe starts from original audio and reruns decoding, normalization, extraction, cleaning, and evaluation. They are separate operations because they test different hypotheses.

## Transposition-aware Similarity

Melody Match evaluates contour after a global semitone transposition so key and octave differences do not obscure whether the melodic shape was preserved. Absolute pitch remains visible as a diagnostic.

## Promotion Discipline

Normal Mode defaults and cleaner logic are promoted only after full persisted-dataset evaluation, category review, note-count review, and per-recording regression inspection. Improvements in one category cannot justify material damage to another common pattern.

## Human-performance Mismatches

Obvious human-performance mismatches may be excluded from the conservative optimization dataset, but remain visible in the full dataset. Ambiguous low scores remain included. Cleaner tuning must not compensate for a clearly different sung contour or wrong reference association.

## Adaptive Cleaner v2

Keep the global `0.165`-second minimum note duration because lowering it globally restores false notes. Preserve shorter notes only when both boundaries and neighboring phrase context support them. Consolidate narrowly defined continuous semitone drift rather than widening pitch tolerance globally.

## POC Progression

POC progression is gated by persisted Guided Validation criteria. A POC need not be production-perfect, but common-pattern failures block progression. Passing a gate permits the next POC; it does not start that work automatically.

## POC #2 Harmony Boundary

Harmonization consumes the locked Clean Melody as immutable input and returns harmony as a separate sidecar. Key inference, chord boundaries, chord choices, playback, MIDI, and evaluation must not quantize, transpose, reorder, shorten, or otherwise rewrite any melody note. POC #2 uses deterministic symbolic harmony so every choice can be inspected and reproduced. Arrangement, drums, bass, producer interaction, and POC #3 work remain out of scope.

## POC #2 Evaluation

Harmony quality is evaluated with transposed deterministic fixtures and allowed musical properties rather than one mandatory subjective progression. The gate measures melody immutability, determinism, timeline validity, option diversity, duration-weighted chord-tone coverage, broader diatonic compatibility, tonic resolution, and transposition invariance. A passing aggregate cannot excuse mutation or a broken individual timeline.

## Symbolic Harmonizer v1

Promote `symbolic-harmonizer/1`. Keep harmonic rhythm bounded to at most four note-safe regions until meter exists; following every fast onset with a new chord is not considered useful harmonization. Prefer diatonic triads, but permit a chromatic major or minor triad rooted on an actual out-of-scale melody pitch when needed to support the locked melody. This exception adapts harmony to the melody and never edits the melody to fit the inferred key.

## Clean Melody Data and Playback Boundary

Clean Melody note identity and timing are musical data; browser synthesis is a separate rendering concern. Smooth playback with one monophonic oscillator, playback-only bridging of tiny gaps, and envelope/frequency automation. Do not consolidate, retune, extend, or delete notes merely to improve timbre. Clean MIDI generation must reject overlaps, duplicate simultaneous notes, inconsistent durations, and zero/near-zero artifacts. Very short isolated notes remain diagnostics until raw evidence proves they are cleaner artifacts.

## Basic Pitch Evidence Boundary

Basic Pitch remains diagnostic-only in the active pipeline. Persisted evidence shows that it can preserve high-recall attack timing, event density, sustain coverage, and the broader performance activity envelope, but raw notes are frequently fragmented, octave/harmonic-related, overlapping, and polyphonic. A future gated experiment may evaluate Basic Pitch as secondary onset/activity evidence, never as unfiltered Clean Melody output. First test the useful timing and phrasing insights with existing pYIN/onset/RMS evidence. Do not implement a hybrid pipeline without explicit scope and regression criteria.

## Timing Candidate Promotion

Cleaner timing may backtrack a confirmed pitch boundary to nearby attack evidence, but it must not lower the pitch-confidence gate or use a low-confidence pitch value as the note identity. Attack-supported short events still require phrase context; isolated attacks, semitone bridges, overlap, and polyphony remain invalid. Quantitative improvement is necessary but not sufficient: cleaner v3 remains a side-by-side candidate until direct listening confirms it is consistently closer than the locked cleaner-v2 output.

The POC #1.2 listening gate rejected the broad Timing Improved candidate. Do not promote it, regardless of its aggregate metric improvement. Cleaner v2 remains locked. A coherent-fast-phrase boundary repair may be evaluated as a separate sidecar only; it cannot close the fast blocker while other natural fast recordings lack trustworthy pitch evidence.

## POC #1.6.2 Human Audit Metric Boundary

Do not promote evaluation-aligned onset metrics or timing-tolerant identity metrics as a primary tuning gate unless a completed human audit shows a defined, discriminating relationship with perceived melody quality. The completed 20-case VALID audit found the reference alignment plausible in 16 cases, but every pYIN and CREPE rendering was judged `BAD`; correlation is undefined because the human ratings have no variance. Keep alignment evaluation-only, retain pYIN + Cleaner v2 in production, and require a predeclared richer listening scale for any future metric-validation audit.
