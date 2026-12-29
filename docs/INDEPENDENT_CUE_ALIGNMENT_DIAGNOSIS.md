# Independent acoustic cue investigation

The inconsistent energy alignments also perform poorly against a separate spectral timing cue. Some recordings have regional timing differences visible to both detectors; others have detector-specific disagreement. The evidence does not support replacing these labels with automatic global corrections.

No corrections, model changes, or training occurred.

## Fixed method and scope

Evaluated all 638 recordings eligible in the previous temporal cross-validation. Defined the inconsistent cohort before running the new cue: energy-derived early/late shifts differ by more than 50 ms, or an energy-confident direction loses held-out overall or repeated-note support. This selects 199 recordings (150 fit, 49 development); the remaining 439 form a descriptive comparison group, not matched controls. All recordings are from TRAIN.

Used the existing, unchanged spectral-flux baseline: positive log-mel change, 16 kHz audio, 1,024-sample FFT, 160-sample hop, 80 mel bands, no centered padding, median + 2 MAD peak threshold, 30 ms minimum peak spacing. Peak timestamps use the window center (+32 ms). No latency correction or threshold tuning was introduced.

This detector responds to spectral change rather than the energy detector's low/high amplitude crossings. It is a separate extractor, not an independent ground-truth sensor: it shares the waveform and fixed alignment estimator. Previous synthetic evaluation showed false positives in unarticulated controls and poor repeated-attack alignment, so it can corroborate or challenge a proposal but cannot adjudicate timing correctness alone.

Kept the previous early/late split and 280 ms boundary guard. Scored the existing opposite-half ENERGY shift against held-out SPECTRAL attacks, without refitting it. Separately estimated shifts from spectral attacks within each half to examine regional agreement. Confidence-filtered results below use only fitting-half energy confidence.

## Held-out spectral support

| Cohort | Confident directional proposals | Repeated-note support: existing → proposed | Overall support worsens |
|---|---:|---:|---:|
| Inconsistent | 212 | 207/363 (57.0%) → 198/363 (54.5%) | 71/212 (33.5%) |
| Comparison | 652 | 474/1,146 (41.4%) → 824/1,146 (71.9%) | 70/652 (10.7%) |
| Inconsistent, development only | 56 | 52/97 (53.6%) → 47/97 (48.5%) | 15/56 (26.8%) |

Without confidence filtering, repeated support barely improves in the inconsistent cohort: 323/714 (45.2%) to 334/714 (46.8%), compared with 631/1,582 (39.9%) to 1,103/1,582 (69.7%) in the comparison group.

Of the 64 confident directions previously found to harm repeated-note energy support, 36 also harm repeated-note spectral support, 8 improve it, and 20 tie. Thus a substantial part of the repeated-note failure is corroborated by a different acoustic cue.

Across both cohorts, spectral support does improve overall (6,556/16,072 to 10,418/16,072). The concern is specifically the inconsistent subgroup, rather than universal rejection of energy-derived shifts. Cohort selection uses earlier energy results; differences are descriptive and do not establish causation or a prospective acceptance rate.

## What causes the inconsistency?

119 recordings had energy early/late shift differences exceeding 50 ms. The spectral estimates separate these into three patterns:

| Pattern | Recordings | Both spectral halves confident |
|---|---:|---:|
| Spectral shift also changes >50 ms in the same direction | 59 | 15 |
| Spectral shifts stay within 50 ms | 45 | 18 |
| Spectral shift changes >50 ms in the opposite direction | 15 | 3 |

The first pattern is compatible with local annotation timing differences or acoustic ambiguity shared by both methods. It does not establish annotation drift. The latter two patterns indicate detector disagreement, rather than a well-supported global timing correction. Low-confidence estimates and search-boundary hits remain untrusted.

Representative cases with both spectral halves confident (all shifts are residuals relative to saved labels):

| Recording | Energy early / late | Spectral early / late | Interpretation |
|---|---:|---:|---|
| `M04_0090_0002_2_D` | +180 / -170 ms | +150 / -190 ms | Both cues support a large regional difference; one global shift is unsuitable. |
| `M05_0214_0001_2_D` | +80 / -240 ms | +80 / +70 ms | Spectral cue is stable; energy late-half proposal is disputed. |
| `M03_0317_0001_1_DD` (development) | +200 / -190 ms | -150 / -90 ms | Cues imply opposite regional changes; no reliable correction established. |

Across half-recording fits, cues agree within 30 ms in 267/398 (67.1%) inconsistent cases versus 716/878 (81.5%) comparison cases. Median signed spectral-minus-energy difference is -10 ms in both groups. A single constant difference between detector timestamp conventions cannot explain the large opposing shifts in the examples.

## Volume and articulation diagnostics

Median absolute early/late RMS difference is 1.64 dB in the inconsistent group versus 1.49 dB in comparison recordings. In development alone it is 1.39 dB in both groups. This simple volume measure offers no clear separation; it does not rule out local amplitude changes.

For repeated onsets, measured the ratio of the 10th to 90th percentile of 5 ms smoothed power in fixed +/-150 ms windows around existing aligned labels. Median per-recording ratios are 0.0054 versus 0.0028, respectively. Both groups show deep energy dips under this crude measure. These windows depend on uncertain existing labels and are not a verified measure of articulation. The diagnostic does not establish articulation as the cause of inconsistency.

## Decision and next step

Keep the inconsistent recordings excluded from any proposed automatic relabeling. Do not automatically promote the comparison group either: its 70 confident overall regressions and 62 repeated-note regressions against spectral evidence still need protection.

The next useful experiment is an abstention rule that requires regional and cross-cue agreement, evaluated on a separate reserved set before any label changes. The present data can motivate such a rule but cannot independently validate thresholds selected from these results. Where the cues disagree, preserve the existing labels and flag uncertainty rather than selecting whichever detector gives the better score. No such rule was implemented or applied in this investigation.

## Artifacts and verification

`data/local-tests/independent-cue-alignment-v1/` contains:

- `run.py`: isolated offline experiment.
- `plan.json`: fixed cohort, detector, evaluation, and diagnostic definitions.
- `report.json`: per-recording spectral attack times, both spectral shift estimates, held-out support for unchanged energy proposals, acoustic diagnostics, and cohort summaries.
- `diagnosis.json`: recording keys for the three regional disagreement patterns.
- `provenance.json`: source/input hashes and zero-correction record.

Docker run completed with exit code 0. Dataset, source, and previous artifacts were mounted read-only. Verified before/after hashes for all 638 audio/MIDI/alignment triplets, the frozen estimator, decoder, metrics source, and preceding reports. Checked 638 unique results, exact reuse of prior energy shifts, support bounds, and directional count accounting. No new dependencies, production source changes, model updates, or annotation writes.

Reproduce from repository root:

```sh
docker run --rm --network none -e PYTHONPATH=/app -e PYTHONDONTWRITEBYTECODE=1 \
  -e OPENBLAS_NUM_THREADS=2 \
  -v "$PWD/backend:/app:ro" \
  -v "$PWD/data/benchmarks/humtrans:/data:ro" \
  -v "$PWD/data/local-tests/energy-alignment-v1:/frozen:ro" \
  -v "$PWD/data/local-tests/real-energy-alignment-v1:/previous:ro" \
  -v "$PWD/data/local-tests/cross-attack-alignment-v1:/cross:ro" \
  -v "$PWD/data/local-tests/independent-cue-alignment-v1:/audit" \
  myproducer-poc:hum-song-pyin python /audit/run.py
```
