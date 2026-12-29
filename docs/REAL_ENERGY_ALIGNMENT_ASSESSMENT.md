# Frozen energy alignment on real humming

Assessed 640 real HumTrans TRAIN recordings without applying corrections. The candidate produces plausible acoustic alignment hypotheses, but this assessment does not validate automatic relabeling. There is a substantial positive timing difference from existing labels, including labels that passed the previous screening.

## Fixed procedure

Used the unchanged candidate frozen in `data/local-tests/energy-alignment-v1/frozen-plan.json` (SHA256 `f6061de56393e4834dad5cb87ea41049e2284d2e43a859a65efd267e04936386`). No parameters were selected using these results. The persisted manifest supplies 512 fit and 128 development recordings, all from TRAIN; VALID and TEST were not evaluated.

Loaded each waveform at 16 kHz and detected attacks with the frozen energy hysteresis algorithm. Searched residual shifts from -250 to +250 ms in 10 ms steps relative to the existing saved global alignment. Positive residual means later label timing. Used onsets between 0.4 seconds and duration minus 0.4 seconds: 16,620 eligible onsets, excluding 657 near/outside those edges. All candidate shifts exist only in the diagnostic report.

Confidence remains the synthetic benchmark heuristic: at least 50% one-to-one onset support within 30 ms, objective margin at least 0.05 against shifts at least 50 ms away, and no search-limit hit. It is not a calibrated probability for real humming.

## Results

| Group | Recordings | Confident proposals | Within 20 ms of existing labels, all proposals | Median residual, all proposals |
|---|---:|---:|---:|---:|
| Fit, screen passed | 171 | 144 | 36 | +50 ms |
| Fit, review required | 341 | 192 | 20 | +60 ms |
| Development, screen passed | 37 | 32 | 4 | +50 ms |
| Development, review required | 91 | 48 | 10 | +60 ms |
| All | 640 | 416 (65.0%) | 70 (10.9%) | +60 ms |

224 recordings abstained; 21 proposals hit a search boundary and all abstained. Among the 416 confident proposals, 271 exceed 50 ms in absolute shift and 95 exceed 100 ms; just 45 are within 20 ms. Median confident residual is +60 ms, and the 90th percentile absolute confident shift is 150 ms.

Only 40/208 previously screen-passed recordings remain within 20 ms of their existing labels. Those labels are provisional, so this is disagreement, not a measured error rate. The prior screening and current energy method detect different acoustic evidence.

In diagnostic comparisons using hypothetical shifted timestamps in memory, one-to-one energy support rises from 2,552/16,620 (15.4%) to 9,847/16,620 (59.2%). For repeated-pitch onsets, support rises from 394/2,388 (16.5%) to 1,391/2,388 (58.2%). Repeated-subset matches are computed separately. These increases are not independent validation: the proposal was selected to improve agreement with these same detected attacks. They are not learned-model detection scores.

The recording `F01_0009_0001_1_D` lacks saved `status: usable` and remains review-required. Its acoustic proposal passes the frozen confidence rule despite that metadata issue. Acoustic confidence must not override the existing data-integrity screening; no promotion is performed here.

## Interpretation and next experiment

Synthetic success has not established real-voice timing correctness. A +50–60 ms median disagreement could reflect annotation convention, energy attack latency, or both. Global shifts also cannot resolve local annotation drift or missing articulation. The report cannot distinguish these causes without an independent check.

Keep automatic correction and training expansion paused. Next, test within-recording consistency without relabeling: estimate shifts from one subset of attacks and evaluate acoustic support on disjoint attacks, including repeated-note attacks separately, then reverse the subsets. Agreement across independent portions would test whether a global offset generalizes rather than fitting local peaks; it would still not establish absolute attack-time truth. This remains automatic and needs no new user recordings.

## Reproducibility and verification

Artifacts in `data/local-tests/real-energy-alignment-v1/`:

- `run.py`: isolated assessment runner.
- `plan.json`: fixed procedure and full recording groups.
- `report.json`: per-recording attack times, eligible onsets, original shift, proposed residual/total shift, confidence, support, and grouped summaries.
- `provenance.json`: before/after verified SHA256 fingerprints for every audio, MIDI, and saved alignment; protected code/manifest/screening hashes; runner hash; zero applied corrections.

Ran offline in `myproducer-poc:hum-song-pyin`, with application code, dataset, and frozen plan mounted read-only and only the diagnostic directory writable. Completed with exit code 0. Verified 640 unique records, proposal support arithmetic, residual/total shift consistency, note exclusion accounting, and abstention at search limits. Frozen candidate, decoder, metric source, manifest, screening report, and all 1,920 per-recording input files were unchanged. No model training, decoder changes, or source annotation writes occurred.

Reproduce from repository root:

```sh
docker run --rm --network none -e PYTHONPATH=/app -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$PWD/backend:/app:ro" \
  -v "$PWD/data/benchmarks/humtrans:/data:ro" \
  -v "$PWD/data/local-tests/energy-alignment-v1:/frozen:ro" \
  -v "$PWD/data/local-tests/real-energy-alignment-v1:/audit" \
  myproducer-poc:hum-song-pyin python /audit/run.py
```
