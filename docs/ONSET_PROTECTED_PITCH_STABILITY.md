# Onset-protected pitch stability

2026-12-01: enabled a modest stability improvement in the learned decoder after a fixed paired development comparison. No model retraining or label changes were performed. The public pYIN Hum Song route was not switched to the learned model.

## Behavior

The learned decoder now retains the last accepted voiced pitch across a new voiced pitch run shorter than three frames (30 ms), unless that run contains a detected onset peak. A pitch run lasting at least three frames is accepted from its original first frame, avoiding a confirmation delay in the emitted timeline. Silence boundaries, notes starting after silence, and onset-supported short notes are preserved. Existing onset-region selection, local-peak suppression, and refractory rules remain in place.

Metadata identifies the decoder as `onset-protected-stability/3`, records `pitch_stability_frames: 3`, and describes onset protection. The explicit `pitch_stability_frames=1` option reproduces the earlier pitch-change behavior for controlled comparisons. The duration was fixed before evaluation; no development threshold sweep was run.

## Paired evaluation

Used the original frozen temporal checkpoint and cached source-audio features for all 128 persisted TRAIN-dev recordings. Both arms used identical logits and unchanged references. These cached inputs omit the PCM16 web-normalization round trip used in the preceding pYIN benchmark, so baseline match counts differ slightly from that report. Comparison below is paired within this experiment.

| All 128 development recordings | Previous decoder | Stable decoder |
| --- | ---: | ---: |
| Emitted notes (3,342 references) | 5,647 | 5,461 |
| Unmatched estimated boundaries | 4,759 | 4,577 |
| Ordered-pitch F1 | 61.13% | 61.84% |
| Exact-pitch repeated matches within 30 ms | 128/454 | 128/454 |
| Exact-pitch repeated matches within 100 ms | 270/454 | 269/454 |
| All exact-pitch boundary matches within 30 ms | 888 | 884 |

All 128 individually matched repeated events at 30 ms were retained; the equal count does not conceal lost events offset by gains elsewhere. On the 37 screen-passed development recordings, emitted notes fell from 1,569 to 1,516, unmatched estimates from 1,182 to 1,131, and melody F1 rose from 68.58% to 69.38%; all 45/93 strict repeated matches were retained. The flagged group also retained its 83/361 strict repeated matches and improved melody F1.

The fixed gate passed overall and on the screen-passed group: preserve strict repeated matches, reduce unmatched estimates, and preserve melody F1. Tradeoffs remain: four other strict boundary matches were lost overall, and one repeated match at the wider 100 ms tolerance was lost. Unmatched estimates include timing and pitch errors, not only excess splits. This is a small improvement, not a solution to all excessive segmentation or a guarantee that every genuine short note is preserved. A real short pitch change without detected onset evidence can still be suppressed.

The development set has been inspected in earlier work; it is not an independent final test or proof of production readiness. No deployment or automatic checkpoint promotion was performed.

## Verification and artifacts

79 focused tests passed across learned transcription, metrics, and alignment confidence. The new default-path regression failed before enabling persistence for the intended reason: an unsupported one-frame pitch excursion created extra boundaries. It passes after the fix. The same behavioral fixture checks repeated attacks, onset-supported short pitches, sustained pitch changes, silence, and a short note starting after silence. Metadata tests cover the new decoder version and settings.

`data/local-tests/stable-decoder-v1/` contains the fixed comparison script, metric implementation, per-event results, event-retention verification, and provenance. Reproduce with the existing `myproducer-poc:hum-song-pyin` image, networking disabled, `PYTHONPATH=/app`, `backend` read-only at `/app`, `cleaner-onsets-v1` read-only at `/cache`, and a copy of this artifact directory writable at `/audit`; run `python /audit/run.py`. Both baseline and candidate explicitly select their persistence settings, so the comparison remains reproducible after changing the default.
