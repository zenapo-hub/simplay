# Agreement-based abstention rule: separate validation

The frozen rule failed its predeclared diagnostic checks. It accepted 14/128 recordings (10.9%) and improved aggregate held-out acoustic support, but provided too little repeated-note evidence and still admitted a repeated-note regression. No corrections were applied.

## Separate recordings and frozen procedure

Selected 128 official HumTrans VALID keys by deterministic SHA256 ordering (`agreement-validation-v1:` plus key), excluding every key in the saved fit, TRAIN-development, and VALID-evaluation manifests. These recordings are distinct from the 640 used in the preceding alignment investigation; audio SHA256 comparisons also found no exact duplicates against that set. This establishes separation from these experiments, not a claim that no other historical process ever inspected a VALID file. TEST was not evaluated.

Before loading validation audio or MIDI, saved `data/local-tests/agreement-rule-validation-v1/frozen-plan.json`, including the selected keys, candidate hash, runner hash, thresholds, evaluation design, and pass criteria. The runner verified its own hash and the unchanged frozen candidate. No thresholds were modified after the run.

For each recording:

1. Start from original MIDI timestamps, without activity prealignment or saved annotation corrections. The candidate searches +/-250 ms, so larger timing offsets may trigger abstention or poor support. This baseline differs from the saved-alignment baseline of the prior TRAIN experiments; scores are not directly comparable.
2. Divide the waveform into thirds. Exclude onsets within 280 ms of internal boundaries and 400 ms of outer boundaries. Require at least four onsets per region and no reference issues.
3. Estimate energy and spectral shifts independently in the first and last thirds. Require all four estimates to pass the frozen confidence rule, each cue's two regional shifts to agree within 20 ms, and energy versus spectral shifts to agree within 30 ms in each region.
4. If accepted, propose the mean of the first/last energy estimates. Evaluate that fixed shift on the middle third, which was not used to select the shift or decide agreement. Score repeated-pitch onsets separately.

The middle region's onset count determines eligibility, but its attack timings and support scores do not enter acceptance or proposal selection. Whole-recording detector normalization remains shared. These are held-out acoustic-support diagnostics, not known physical onset accuracy or model transcription scores.

## Results

| Measure | Result |
|---|---:|
| Validation recordings | 128 |
| Accepted | 14 (10.9%) |
| Abstained | 114 (89.1%) |
| Insufficient onsets across thirds | 10 |
| Accepted held-out onsets | 135 |
| Accepted held-out repeated onsets | 13 across 8 recordings |

Abstention reasons overlap: unconfident region/cue 91, energy regional disagreement 73, cross-cue disagreement 70, spectral regional disagreement 69, insufficient region onsets 10.

On accepted recordings, hypothetical shifts in memory produced:

| Held-out support | Existing timestamps | Proposed timestamps |
|---|---:|---:|
| Energy, all onsets | 14/135 (10.4%) | 77/135 (57.0%) |
| Spectral, all onsets | 53/135 (39.3%) | 97/135 (71.9%) |
| Energy, repeated onsets | 0/13 | 8/13 |
| Spectral, repeated onsets | 3/13 | 9/13 |

One accepted recording loses overall energy support. One accepted recording with repeats loses repeated-note spectral support: 1/8 (12.5%). Aggregate improvement therefore does not demonstrate reliable repeated-note protection.

## Frozen checks

| Check fixed before validation | Outcome |
|---|---|
| Accept at least 10% of recordings | Pass: 10.9% |
| At least 30 held-out repeated onsets among accepted recordings | Fail: 13 |
| No aggregate overall or repeated support loss for either cue | Pass |
| At most 5% of accepted recordings with repeats lose repeated support on either cue | Fail: 12.5% |

These are diagnostic engineering criteria, not a statistically powered certification. The repeated-note sample is particularly small. The result is a failure to validate this rule, not proof that agreement-based abstention can never work.

## Accepted failures

- `F05_0429_0002_2_D`: proposed +85 ms. Spectral overall support improves from 6/14 to 12/14, but repeated support drops from 1/2 to 0/2. Energy repeated support remains 0/2. Regional/cross-cue agreement on surrounding notes did not protect the middle repeated attacks.
- `F01_0348_0002_1_D`: proposed +210 ms. Held-out energy support drops from 3/6 to 2/6; spectral support remains 4/6. No held-out repeats in this case.

## Decision

Do not enable automatic relabeling with this rule. Preserve the frozen result rather than tuning thresholds on this validation set. If continuing with the same rule, expand evaluation to another reserved batch to obtain enough accepted repeated attacks and estimate regression frequency more reliably. A revised rule addressing local repeated-note support would need its own fresh validation set; agreement between outer regions alone is insufficient evidence.

## Artifacts and verification

The experiment directory contains `run.py`, `frozen-plan.json`, `report.json`, `provenance.json`, and `verification.json`. The report includes every accept/abstain decision, regional estimate, and held-out metric.

Offline execution completed with exit code 0: this indicates the experiment completed, not that its quality checks passed (`passes_all_checks` is false). Numerical contract controls verified acceptance of agreeing estimates and abstention for regional conflict, cue conflict, and low confidence. Checked all 128 records for decision consistency and support bounds; verified exact reuse of the frozen runner and no duplicated audio against the preceding 640 recordings.

Audio/MIDI, application source, and existing artifacts were mounted read-only. Before/after hashes verified 256 audio/MIDI files and protected source/manifests unchanged. No labels, alignments, model weights, or decoder code were changed.

Reproduce from repository root:

```sh
docker run --rm --network none -e PYTHONPATH=/app -e PYTHONDONTWRITEBYTECODE=1 \
  -e OPENBLAS_NUM_THREADS=2 \
  -v "$PWD/backend:/app:ro" \
  -v "$PWD/data/benchmarks/humtrans:/data:ro" \
  -v "$PWD/data/local-tests/agreement-rule-validation-v1:/audit" \
  myproducer-poc:hum-song-pyin python /audit/run.py
```
