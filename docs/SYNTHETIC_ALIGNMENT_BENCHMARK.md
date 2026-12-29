# Automatic alignment benchmark with independently known attack times

Built and run on 2026-12-01. The reusable benchmark generates deterministic waveform/MIDI pairs with sample-level timing, injects annotation shifts, and measures absolute alignment error. It does not use real recordings, learned-model predictions, or real annotation files.

## What was generated

42 audio/MIDI pairs: six fixed seeds for each of seven profiles. Six observable profiles cover detached sustained notes with breath gaps, contiguous repeated same-pitch attacks, vibrato, added noise, soft attacks, and mixed conditions. A seventh profile is a continuous same-pitch negative control with six MIDI divisions but only one physical attack. Its internal divisions are intentionally unidentifiable from audio.

Audio uses low harmonic components as a humming-like voiced proxy, amplitude envelopes, optional 5.5 Hz vibrato, and optional noise at 20 or 15 dB SNR. It is not a validated human-voice simulator. Profiles use attack ramps from 8 to 80 ms and varied note durations from 350 to 1,050 ms.

Authoritative truth is the integer sample where the programmed amplitude-attack envelope begins at 16 kHz. This is independent of spectral peak detection and does not claim that envelope start equals perceived onset. JSON fixtures preserve sample positions, physical attack counts, synthesis settings, seeds, and WAV/MIDI hashes. MIDI is a tick-quantized export; round-trip checks require onset and offset errors no greater than 0.3 ms. Audio is reloaded from the saved PCM16 WAV before evaluation.

## Fixed alignment test

The estimator is the same fixed strong-spectral-change alignment method used in the preceding real-label calibration: median-plus-two-MAD peaks separated by 30 ms, physical window-center timestamps, a 20 ms Gaussian distance objective, and a ±250 ms search in 10 ms steps. Confidence requires sufficient one-to-one onset support, separation from competing shifts, and an optimum away from the search boundary. It was not tuned to these fixtures.

Each file was evaluated with annotation shifts of -120, -80, -40, 0, +40, +80, and +120 ms: 294 total trials. Absolute recovery error is the known injected shift plus the proposed correction. Observable profiles must individually achieve at least 90% recovery within 20 ms and at least 90% zero-shift stability. Negative controls must produce confident proposals in no more than 5% of trials.

## Results

| Profile | Absolute recovery within 20 ms | Median absolute error | Gate |
| --- | ---: | ---: | --- |
| Clean detached notes | 42/42 | 20 ms | Pass |
| Repeated same-pitch attacks | 26/42 | 20 ms | Fail |
| Vibrato | 42/42 | 10 ms | Pass |
| Added noise | 42/42 | 0 ms | Pass |
| Soft attacks | 42/42 | 0 ms | Pass |
| Mixed conditions | 42/42 | 10 ms | Pass |

The aggregate observable score is 236/252 (93.7%), but that conceals the repeated-attack failure (61.9%). Only five of six unshifted repeated-attack fixtures stayed within 20 ms, also failing that profile's 90% criterion.

For the unarticulated negative controls, seven of 42 trials received confident proposals (16.7%), exceeding the 5% limit. None of those seven proposals was within 20 ms of the programmed MIDI grid. Recovery accuracy is not the proper primary metric for this control: internal audible attacks do not exist, so the aligner should abstain instead of claiming support. Periodic or incidental spectral fluctuations must not be treated as proof of real note boundaries.

The overall alignment quality gate failed. The tool exits with code 2 when a completed benchmark fails its quality criteria; this is distinct from a crash or failed unit tests.

## Interpretation

The estimator can recover many controlled global shifts, so its failure on real labels cannot be attributed solely to a reversed correction sign or complete inability to recover offsets. However, repeated attacks remain difficult even with known synthetic timing, and confidence is unreliable when internal attacks are absent. These failures block automatic real-data relabeling.

Synthetic success would still not establish transfer to real humming. The current evidence is narrower: five generated acoustic profiles pass, while the critical repeated-attack and abstention profiles fail. The next alignment experiment should target those failures using this fixed fixture set, followed by new held-out synthetic seeds and a separate real-audio check. This turn did not tune or change the aligner, decoder, training targets, or real annotations.

## Running it

From the backend environment:

```sh
python -m app.synthetic_alignment_benchmark \
  --output ../data/local-tests/synthetic-alignment-v1
```

The default is six seeds per profile; `--seeds` changes the number. Use a new output directory to preserve existing evidence. Exit code 0 means every quality gate passes; code 2 means results were saved but one or more gates failed.

The implementation is `backend/app/synthetic_alignment_benchmark.py`. Results, fixed plan, 42 WAV files, 42 MIDI files, 42 truth JSON files, and provenance are under `data/local-tests/synthetic-alignment-v1/`.

23 focused tests passed across the new benchmark and existing metrics. New tests check persisted waveform timing and silence gaps, MIDI round-trip precision, deterministic synthesis, the absence of internal attack envelopes in negative controls, correction sign against independently supplied exact peak times, and abstention without acoustic evidence. The full run validates MIDI timing on every exported fixture. No manual recordings or labeling are required.
