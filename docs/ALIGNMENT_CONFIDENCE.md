# Automated alignment-confidence screening

Implemented 2026-12-01 in `backend/app/alignment_confidence.py`, with enforcement in the main `learned_transcriber.train()` path before model construction or training. Existing research scripts that train heads directly do not call this gate; use the main trainer for subsequent scaled runs. There is no automatic relabeling or exclusion path in this change.

## Checks

The versioned `alignment-confidence/1` policy checks:

- Missing, invalid, unreadable, or non-finite evidence, including missing alignment status.
- Saved alignment at the ±750 ms search boundary.
- Activity correlation below 0.30.
- Ambiguous global alignment: best activity-correlation score exceeds the best alternative at least 100 ms away by less than 0.02.
- Recomputed best shift differs from the saved shift by more than one 10 ms frame.
- Repeated attacks outside the available frame range.
- Fewer than 50% of in-range repeated attacks have a positive log-mel-change peak within 30 ms.
- More than 25% of in-range repeated attacks have multiple nearby acoustic peaks.

These are conservative engineering screening thresholds, not calibrated confidence probabilities or proof that annotations are wrong. They were not tuned to improve a development score. Acoustic peaks are a proxy and may be absent for valid gentle articulation. Recordings without repeated attacks have local repeated-attack support marked null rather than an invented perfect score; the global checks still apply.

Activity correlation reproduces the existing left-edge frame convention. Acoustic support explicitly uses the 32 ms window-center offset. Neither calculation changes labels or decoded timestamps. Local support means a nearby acoustic candidate, not a verified one-to-one note match.

## Report and gate

The audit writes per-recording reasons, global-shift scores and ambiguity margin, local repeated-attack evidence, and SHA-256 fingerprints of the audio, MIDI, and alignment files. Inputs are checked before and after analysis to detect changes during the audit. Original files are never written.

The main trainer requires `alignment-confidence.json` in its artifact root. It rejects a missing or outdated policy report, missing requested recording entries, flagged training entries, and fingerprints that no longer match current inputs. Development recordings may retain screening flags, but still require current evidence; the trainer does not discard or relabel them. Fit/development overlap is rejected. A partial audit cannot authorize training on unaudited recordings. There is no skip flag. The report's `review_required` status indicates unresolved evidence, not a requirement for the user to manually label recordings. A future automated repair process must preserve originals, rerun the audit, and validate its policy independently; this report alone never authorizes relabeling.

Run from the backend environment:

```sh
python -m app.alignment_confidence \
  --data-root ../data/benchmarks/humtrans/source \
  --artifact-root ../data/benchmarks/humtrans/learned \
  --manifest ../data/benchmarks/humtrans/learned/fresh-repro-manifest.json
```

The optional `--fit-limit` and `--dev-limit` support small diagnostic audits; `--output` writes to a separate report location. Exit code 0 means all audited recordings passed the screen; 2 means the report was written with unresolved flags. Dataset access is restricted to TRAIN; no official VALID/TEST annotations are opened. Keep development references fixed rather than silently filtering them to improve scores.

## Full persisted-split audit

Audited all 512 fit and 128 development recordings. The report is installed at `data/benchmarks/humtrans/learned/alignment-confidence.json`, with an archived copy and provenance in `data/local-tests/alignment-confidence-v1/`.

| Group | Screen passed | Flagged |
| --- | ---: | ---: |
| TRAIN-fit | 171 | 341 |
| TRAIN-dev | 37 | 91 |
| Total | 208 | 432 |

Flag counts overlap: 314 recordings have weak repeated acoustic support, 132 ambiguous global shifts, 130 search-boundary shifts, 72 weak activity correlations, 16 repeated attacks outside the frame range, 15 ambiguous local acoustic peaks, eight saved/recomputed shift disagreements, and one missing/invalid evidence record. The latter has no saved alignment status. None were relabeled or removed.

`F01_0295_0002_2_D`, which dominated the previous early-onset errors, is flagged for ambiguous global alignment. A direct gate check against the installed report confirmed that the original all-recording gate blocked the current full manifest. The subsequent fit/evaluation separation still blocks the 341 flagged fit recordings while allowing unchanged flagged development references to be evaluated. A passing screen is necessary for the main training path, not sufficient evidence of model quality or permission to alter labels.

## Verification

76 focused tests passed across alignment confidence, learned transcription, and metrics. New generated-audio/MIDI tests exercise successful audit and admission, preservation of source labels, stale audio/MIDI/alignment rejection, refusal of missing or flagged evidence through the actual training entry point, and lack of confidence when continuous voicing supplies no attack evidence. The full audit completed with expected exit code 2 for flags. Production inference and model weights are unchanged.
