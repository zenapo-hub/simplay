# Recovery candidate for the rejected hum

Prepared a revised transcription of the same 5.28-second recording, using independent CREPE evidence and sampled-piano rendering. This is a single-recording exploratory candidate, not a production change or a validated accuracy improvement. No training occurred.

## Evidence resolving the pitch disagreement

The original frozen learned model is not a safe substitute on this recording. At 1.3–1.6 seconds, CREPE's median MIDI estimate is 53.70 with median periodicity 0.95. The strongest spectral peak is 181.15 Hz (approximately MIDI 53.64), with peaks near integer multiples. This corroborates the original pYIN F-sharp-3 register, rather than the learned model's F-sharp-4.

The missing region at 1.7–1.85 seconds has a strong peak near 122.56 Hz and CREPE periodicity 0.90; the 3.25–3.6-second region has strong low-frequency peaks around 113–121 Hz with CREPE periodicity 0.91. The 4.4–4.7-second ending has a dominant 87.89 Hz peak and CREPE median MIDI 41.26 with periodicity 0.86. This supports a low ending rather than the learned model's MIDI 57. These frequency estimates support fundamental-pitch interpretation; they do not independently establish intended quantized notes.

## Candidate construction

Used the repository's existing full CREPE/Viterbi extractor without retraining. Retained frames with periodicity >=0.55 and RMS above a recording-noise threshold (three times tenth-percentile frame RMS, at least 0.0001). Initially tried 10% of peak RMS, but inspection showed that cutoff rejected the clearly periodic quiet ending: median RMS 0.02339 versus the 0.035284 cutoff. Preserved that initial candidate in `initial-candidate-notes.json` and revised the activity gate locally. This change was informed by this recording; it is not a frozen held-out result.

Within contiguous accepted regions, dynamic programming fits integer pitches with capped squared pitch error, weighted by periodicity, a fixed pitch-switch cost of 12, and minimum eight-frame/80 ms segments. Each segment retains its acoustic time interval. This reduces fluctuating semitone fragments without choosing pitches from the learned model or imposing a musical key. It is not a trained model and no production decoder was edited.

Repeated attacks can be separated by voiced gaps. Internal same-pitch rearticulation without a gap is not modeled, so the candidate is not ready as a general repeated-note solution. Short pitch glides may still become discrete notes.

## Concrete difference

| Measure | Rejected output | Recovery candidate |
|---|---:|---:|
| Emitted notes | 8 | 8 |
| Total note span | 1.511 s | 3.17 s |
| Notes shorter than 165 ms | 5 | 2 |
| Ending | Several short F2/F-sharp2 fragments | One F2 segment, 4.02–4.87 s |

The middle C3/B2-region phrase is restored instead of mostly dropped. Increased note span alone is not an accuracy score. There is no verified intended melody or listener approval for the candidate.

## Artifacts and checks

`data/local-tests/latest-hum-recovery-v1/index.html` compares original, rejected, and revised audio. `piano.wav` is the revised sampled-piano candidate; `melody.mid` contains its actual note events. The existing frontend piano planner generates `piano-plan.json`, and the renderer uses the same sample assets and timing conventions as the prior comparison. The original source is mounted read-only; hashes confirm it is unchanged.

`evidence.json` stores raw CREPE frames, region spectra, and the pre-existing CREPE cleaner's output. `candidate.py` contains the isolated segmentation and verifies sustained vibrato is not split while a real multi-semitone transition is retained. It checks positive durations and nonoverlapping intervals. `candidate-policy.json` records exploratory settings. `comparison.json` records rendering provenance and validates the candidate plan against its emitted notes. There were no source annotation, model-weight, or production application changes.

The standard app still uses its existing transcription. The revised WAV/MIDI are a reviewable repair candidate for this exact recording, not a silent promotion.
