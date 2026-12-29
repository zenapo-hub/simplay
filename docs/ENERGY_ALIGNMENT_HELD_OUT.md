# Repeated-attack alignment and abstention improvement

2026-12-01: a waveform-energy candidate passed the synthetic development benchmark and an unchanged held-out evaluation. This fixes the two demonstrated weaknesses on the tested synthetic distributions. It has not been validated on real humming and does not authorize relabeling, decoder changes, or larger training runs.

## Candidate

Added `energy_attack_times` and the optional `--method energy` path to `app.synthetic_alignment_benchmark`. The original spectral method remains available as `--method flux`, including as the CLI default for baseline reproducibility.

The candidate smooths squared waveform amplitude over 5 ms. It derives an energy floor and upper level from the recording's 10th and 90th percentiles, then uses hysteresis: a candidate must first reach the low level (3% of the dynamic range above the floor) and subsequently cross the high level (20%). The timestamp backtracks to the last low-energy sample with a fixed 5 ms edge adjustment. Candidate attacks must be at least 30 ms apart. Silence/near-zero dynamic range yields no candidates.

This requires a substantial energy excursion rather than treating any relative spectral fluctuation as an attack. The Gaussian alignment search and ambiguity/support checks are unchanged. The candidate receives only audio and sample rate, never synthetic profile names, programmed attack samples, or MIDI note pitches.

## Development and freeze

Used the original six seeds per profile, 1701–1706. The first energy candidate passed all six observable profiles, including 42/42 repeated-attack trials, and abstained on all 42 unarticulated controls. No additional parameter sweep was performed.

Before held-out evaluation, saved the source SHA-256, parameters, seeds, and evaluation plan. The held-out set uses seeds 2701–2720: 20 new recordings for each of seven unchanged profiles, or 140 audio/MIDI pairs and 980 shifted-label trials. Both methods received byte-identical generated WAV and MIDI files. No candidate parameters changed after the held-out run began.

The gate requires each observable profile to recover at least 90% of shifts within 20 ms, retain at least 90% zero-shift stability, and provide confidence on at least 50% of trials. Negative controls may produce confident proposals in at most 5% of trials. The confidence-coverage requirement prevents passing by abstaining on every observable case.

## Held-out results

| Metric | Original spectral method | Frozen energy candidate |
| --- | ---: | ---: |
| Repeated attacks recovered within 20 ms | 47/140 | 140/140 |
| Unshifted repeated cases within 20 ms | 5/20 | 20/20 |
| Confident repeated-attack cases | 31/140 | 140/140 |
| Confident proposals on unarticulated controls | 16/140 | 0/140 |
| Other five observable profiles recovered within 20 ms | 700/700 | 700/700 |
| Overall quality gate | Fail | Pass |

All 840 observable energy-candidate trials were within 20 ms and confidence-approved. The 140 unarticulated trials all abstained. Recovery accuracy on the latter is not a meaningful success criterion: there are no audible internal attacks to identify.

Median absolute error for the energy method was 0 ms for clean detached, repeated, vibrato, and noisy profiles; 20 ms for soft attacks; and 10 ms for mixed conditions. Success therefore means within the predefined tolerance, not sample-perfect recovery.

## Additional abstention stress checks

Without changing parameters, used the held-out seeds to create continuous-note controls with either smooth 0.5–1.0 amplitude modulation or continuous ±0.3-semitone, 5.5 Hz vibrato. No internal note envelopes were inserted.

- Smooth volume fluctuations: 0 confident proposals in 140 trials.
- Continuous vibrato: 0 confident proposals in 140 trials.

These controls address ordinary amplitude/pitch variation, but do not establish robustness to every kind of tremolo, transient, noise, or real vocal articulation.

## What this establishes—and what remains

The candidate generalizes to new seeds within the synthetic generator and avoids the known false-confidence examples. These are unseen parameter draws, not independent real voices or new generator families. The generated repeated notes contain pronounced energy dips; real humming can rearticulate without such dips, or contain dips unrelated to note boundaries. The method may abstain or fail in those cases. Its confidence remains an engineering heuristic, not a calibrated probability.

The next permitted stage is a read-only real-audio assessment of coverage, ambiguity, and proposed shifts while preserving original annotations. No real-audio correction assessment, source-label edits, training, or learned-decoder changes were performed in this turn.

## Reproduction and verification

```sh
python -m app.synthetic_alignment_benchmark \
  --method energy --seed-start 2701 --seeds 20 \
  --output ../data/local-tests/energy-alignment-v1/reproduction
```

Use a new output directory to preserve evidence. Run with `--method flux` for the original comparator. Artifacts under `data/local-tests/energy-alignment-v1/` include the development results, frozen plan, both held-out fixture sets/results, additional stress-control script/results, and provenance. The no-network Docker image used was `myproducer-poc:hum-song-pyin`.

24 focused tests passed across synthetic alignment and metrics. New behavior coverage checks repeated-attack timing and known shift recovery, plus absence of confident alignment for continuous-tone controls. Verification checks disjoint development/held-out seeds, identical paired fixture hashes, complete held-out coverage, unchanged frozen candidate source, and unchanged learned-decoder/metric source hashes.
