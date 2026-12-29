# Why the latest piano melody is not faithful

The user's rejection concerns the transcribed melody, not just the instrument. Reproduced all eight saved pYIN note events exactly from the original normalized audio and saved configuration. The sampled-piano renderer therefore played the existing note sequence; it did not cause the pitch/timing differences.

## Concrete findings

For request `9d9a11f2-a076-4887-ad59-7dde1896b959` (5.28 seconds):

- 455 pYIN frames total.
- 323 frames marked voiced by pYIN.
- Only 144 voiced frames pass the application's 0.60 probability threshold: 179/323 (55.4%) are rejected.
- 133 frames lie inside emitted note intervals. The confidence gate accounts for much more lost detector coverage than the subsequent persistence stage on this example.
- Rejected voiced regions include 3.181–3.680 seconds and 3.889–4.365 seconds, approximately half a second each.
- The final eight notes span only 1.511 seconds; five are 81–116 ms long.

These are detector-coverage measurements, not a verified count of missing sung notes. Low-confidence voiced estimates can themselves be wrong or unpitched noise. Lowering the gate indiscriminately is not established as a repair.

Ran the original frozen learned checkpoint once on exactly the same normalized recording, without tuning or training. It produces ten notes spanning 3.14 seconds. However, it disagrees substantially with the current pipeline: around 1.3–1.6 seconds the saved path emits MIDI 54 while the learned model emits MIDI 66; later saved MIDI 41–42 contrasts with learned MIDI 57. It also emits a 10 ms terminal note. More coverage alone does not establish correctness, and this candidate was not promoted.

## Decision

The immediate failure is upstream pitch/voicing and note reconstruction. Sampled piano remains a playback capability, not a transcription fix. Do not declare either current detector accurate on this recording or replace production based only on these detector comparisons. The next repair must establish the fundamental pitch/voicing of the disputed regions and preserve the actual phrase, before optimizing sound or adding accompaniment. The user's rejected recording is now a concrete regression case; no new user recording is required.

Evidence: `data/local-tests/latest-hum-diagnosis-v1/diagnosis.json` contains every raw frame, exact saved events, learned events, rejected regions, and hashes. `run.py` reproduces the diagnosis. The existing checkpoint, normalized source audio, original audio, and saved metadata were verified unchanged. No production code, thresholds, model weights, or source annotations changed in this investigation.
