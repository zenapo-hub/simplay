# POC #1.6: HumTrans Dataset Benchmark

## Decision

**PROCEED TO TARGETED DATASET-DRIVEN TUNING**

The first representative HumTrans validation baseline does not support a production change. CREPE is better than pYIN on coverage, overall frame accuracy, and onset-plus-pitch F1, especially on short notes and large jumps. The gain is real but small in absolute terms, accompanied by more false-positive voicing and unstable-contour cases, and costs substantially more CPU time and memory. Basic Pitch is useful as a fast diagnostic comparator but does not establish a better monophonic production path.

Production remains **pYIN + Cleaner v2**. No model was trained, no production path was changed, and no test-set inference or scoring was performed.

## Scope

This POC replaces the earlier synthetic/local-only evidence boundary with a reproducible benchmark on a deterministic, label-independent sample of the official HumTrans validation split.

- Dataset revision: `c3c8504280cbdef0f00bb8119f16f034bea2bd9f`
- Official split sizes: 13,080 train, 765 validation, 769 test
- Executed baseline: 128 validation recordings selected by `sha256("poc-1.6:" + key)`
- Audio represented: 1,880.21 seconds (31.34 minutes)
- Reference notes represented: 3,545
- Sample composition: 66 female, 62 male, all ten `F01`-`F05` and `M01`-`M05` groups
- Pipelines: production pYIN, full-model CREPE, and Basic Pitch monophonic diagnostic
- Successful runs: 384/384 pipeline-recording pairs
- Train scoring: not run; reserved for future development work
- Test scoring: not run; blocked by default in the runner and forbidden in the review API

This is a sampled validation baseline, not a full-validation or test-set result. It is large enough to expose repeatable pipeline behavior and select the next research direction, but not to make a final architecture or promotion decision.

## Dataset Setup

The source is the authoritative Hugging Face repository:

- Dataset: <https://huggingface.co/datasets/dadinghh2/HumTrans>
- Paper: <https://arxiv.org/abs/2309.09623v2>
- Official scorer: <https://github.com/shansongliu/HumTrans>
- License: CC BY-NC 4.0

Raw assets live only under `data/benchmarks/humtrans/source/` and are ignored by source control. Benchmark results live under `data/benchmarks/humtrans/results/`. Neither path is part of production application storage.

Pinned asset checksums:

| Asset | SHA-256 |
|---|---|
| `train_valid_test_keys.json` | `dc3b3733fd5aeba16b935230036b9356c774d0ccb3fe12aa04ab91aa19855ab5` |
| `all_midi.zip` | `70577e9cca108b315df0348f9195891517434ccdc521a47714aa58dd629f1f43` |
| `all_wav.zip` | `ee2a9a4f24f8f988c55a17ee7fd55251be59d426d65b75ddd43a7571fcdab965` |

The local extracted source occupies approximately 30 GB. Both archives passed `unzip -t`, all 14,614 manifest keys were unique, and validation found no missing/unlisted audio or MIDI, unreadable MIDI, malformed notes, out-of-range pitches, or overlapping reference notes.

Reproduction starts with an explicit license acknowledgement:

```bash
HUMTRANS_ACCEPT_NONCOMMERCIAL_LICENSE=1 scripts/setup_humtrans.sh
docker compose build backend
```

The setup script downloads only the pinned revision, resumes partial downloads, verifies all checksums, extracts to the isolated benchmark root, and validates the dataset adapter.

## Licensing Boundary

HumTrans is distributed under **CC BY-NC 4.0**. Practical consequences for this project:

- The dataset may be used for this research POC and internal non-commercial evaluation with attribution.
- Dataset audio, MIDI, and derived copies must not be committed to the application repository or bundled with production artifacts.
- This POC does not establish permission for commercial model training, commercial fine-tuning, or redistribution in a commercial product.
- Future training is technically supported by the official train split, but must remain non-commercial research unless separate commercial permission is obtained from the rights holder.
- Any publication or shared derivative must preserve attribution, identify modifications, link the license, and avoid implying endorsement.

## Split Discipline

The adapter reads the official `train_valid_test_keys.json` without deriving new split membership.

- `TRAIN`: available for future optimization only.
- `VALID`: used for this baseline and future selection.
- `TEST`: assets were downloaded and unpacked with the complete corpus, but no audio inference, scoring, ranking, tuning, or UI access occurred.

The current CLI and dataset adapter hard-reject TEST with no override. The read-only review API has no TEST route and always returns HTTP 403. Before those guards were finalized, an initial corpus-integrity pass parsed TEST MIDI and reported structural validity; it did not run audio inference or produce per-item metrics, rankings, or artifacts. Current integrity validation checks TEST membership and file presence without opening its MIDI. TEST labels were not used for candidate development, metric selection, pipeline comparison, recommendation, or conclusions.

The validation sample is deterministic and independent of labels:

```bash
docker compose run --rm backend python -m app.humtrans_benchmark run \
  --split VALID --pipeline pyin --sample-size 128 --sample-seed poc-1.6 --workers 4 --overwrite

docker compose run --rm backend python -m app.humtrans_benchmark run \
  --split VALID --pipeline crepe --sample-size 128 --sample-seed poc-1.6 --workers 2 --overwrite

docker compose run --rm backend python -m app.humtrans_benchmark run \
  --split VALID --pipeline basic_pitch --sample-size 128 --sample-seed poc-1.6 --workers 1 --overwrite

docker compose run --rm backend python -m app.humtrans_benchmark aggregate \
  --split VALID --pipeline pyin --pipeline crepe --pipeline basic_pitch \
  --sample-size 128 --sample-seed poc-1.6
```

## Pipeline Configuration

### pYIN

The baseline is the unchanged production pipeline:

- librosa pYIN at 22,050 Hz
- frame length 2,048; hop length 256
- 65.4-1,046.5 Hz range
- voiced-probability threshold 0.60
- median filter 5 frames
- pitch tolerance 0.6 semitones
- stable-pitch duration 80 ms
- maximum unvoiced gap 60 ms
- minimum note duration 165 ms
- Cleaner v2 repeated-note and merge behavior unchanged

### CREPE

The CREPE comparator uses the existing POC #1.4 configuration and the same downstream cleaner where possible:

- torchcrepe 0.0.24, full model
- 16,000 Hz; hop length 160 (10 ms)
- Viterbi decoder
- periodicity threshold 0.21 and 3-frame periodicity median filter
- Cleaner v2 with CREPE timing and confidence settings

### Basic Pitch

Basic Pitch 0.4.0 is diagnostic only:

- identical mono normalization input convention
- existing Basic Pitch event inference
- existing deterministic monophonic melody candidate
- no contour output

The Basic Pitch result is not a proposal to ship a new production pipeline.

## Metric Standard

All inference finishes before reference MIDI is loaded. Reference notes never alter extracted contours, note boundaries, or pitches.

Primary note metrics use deterministic maximum-cardinality one-to-one matching:

- `onset_pitch`: onset error at most 50 ms and exact nearest MIDI semitone; no offset constraint
- `exact`: `onset_pitch` plus offset error at most `max(50 ms, 20% of reference duration)`
- `onset_only`: onset error at most 50 ms, independent of pitch
- `pitch_class`: strict onset/offset rules with pitch modulo 12
- no transposition, time shift, octave correction, or best-octave search

`onset_pitch` is closest to the official HumTrans scorer. The official scorer additionally searches reference octave shifts and is therefore not directly numerically comparable to this stricter, no-correction result.

Frame metrics use a fixed 10 ms, left-aligned grid across the complete audio duration:

- raw pitch accuracy: exact nearest-semitone accuracy on reference-voiced frames
- overall accuracy: pitch-correct voiced frames plus jointly unvoiced frames
- voiced false-positive rate: estimated voiced on reference-unvoiced frames
- voiced false-negative rate: estimated unvoiced on reference-voiced frames

Frame scoring represents cleaned pipeline activity with the retained extractor contour inside emitted note spans. It is not a score of every unconstrained raw extractor frame.

Behavior slices are defined only from the reference:

- fast note: duration at most 250 ms
- repeated note: adjacent equal semitone
- large jump: at least 7 semitones from the preceding note

Failure buckets are non-exclusive recording-level diagnostics: missing, extra, substitution, octave, timing, fragmentation, polyphony, and unstable contour. Counts below are prevalence by recording, not event totals.

## Validation Results

### Overall

| Pipeline | Onset+pitch P/R/F1 | Exact F1 | Onset-only F1 | Pitch-class F1 | Raw pitch acc. | Overall acc. |
|---|---:|---:|---:|---:|---:|---:|
| pYIN | 1.14 / 0.82 / **0.95%** | 0.30% | 11.52% | 0.66% | 23.22% | 27.55% |
| CREPE | 1.88 / 1.78 / **1.83%** | 0.72% | 16.01% | 1.07% | 27.39% | 30.42% |
| Basic Pitch | 1.29 / 1.24 / **1.26%** | 0.72% | 14.51% | 1.03% | 25.44% | 29.04% |

The absolute note scores are low, consistent with the official repository's published 2.7-6.7% validation F1 range for specialized systems. A material contributor is annotation semantics: reference score onsets commonly precede the audible hummed attack by roughly 0.2-0.5 seconds. The strict 50 ms onset metric intentionally exposes this mismatch rather than shifting output to fit the reference.

CREPE beats pYIN on onset-plus-pitch F1 in 21 recordings, ties in 96 (usually both zero), and loses in 11. Its aggregate F1 is 0.87 percentage points higher, but the evidence is not broad enough for an architecture switch.

### Voicing And Segmentation

| Pipeline | Voiced FP | Voiced FN | Mean note-count error | Mean under-segmentation |
|---|---:|---:|---:|---:|
| pYIN | **23.62%** | 46.37% | -7.90 | 27.19% |
| CREPE | 35.88% | **19.31%** | -1.51 | **8.10%** |
| Basic Pitch | 30.48% | 30.56% | **-0.99** | 8.28% |

CREPE's clearest advantage is activity coverage: it removes more than half of pYIN's voiced false negatives and emits a note count much closer to the reference. The tradeoff is a 12.26-point increase in voiced false positives. This matches POC #1.4/#1.5: CREPE finds evidence pYIN misses, but cannot safely replace production voicing decisions without tighter gating.

Only strict exact matches receive onset/offset MAE. They are rare and therefore selection-biased: 9 pYIN, 25 CREPE, and 25 Basic Pitch matches. Their weighted onset MAE is 32.1 ms, 33.7 ms, and 31.3 ms; offset MAE is 38.8 ms, 49.8 ms, and 50.0 ms. These values must not be read as whole-dataset timing quality.

### Fast-Melody Subsets

| Behavior | Reference notes | pYIN onset+pitch F1 | CREPE onset+pitch F1 | Basic Pitch onset+pitch F1 |
|---|---:|---:|---:|---:|
| Fast notes <=250 ms | 685 | 1.57% | **3.34%** | 1.58% |
| Repeated notes | 676 | **2.74%** | 1.97% | 1.81% |
| Large jumps >=7 st | 230 | 0.00% | **0.84%** | 0.00% |

CREPE provides the strongest evidence on short notes and large jumps. pYIN remains better on repeated notes, where stable-pitch segmentation and attack logic matter more than contour coverage. This argues for targeted CREPE-assisted evidence or gating experiments, not a wholesale extractor replacement.

### Failure Prevalence

| Pipeline | Missing | Extra | Timing | Fragmentation | Substitution | Octave | Unstable contour |
|---|---:|---:|---:|---:|---:|---:|---:|
| pYIN | 128 | 128 | 110 | 33 | **25** | 10 | 64 |
| CREPE | 128 | 128 | 114 | 32 | 53 | **6** | 113 |
| Basic Pitch | 128 | 128 | 117 | **9** | 32 | 8 | n/a |

Every recording has unmatched notes under the strict standard. Timing dominates. CREPE has fewer octave-labeled recordings but more substitutions and unstable contours. Basic Pitch has substantially less fragmentation after its monophonic candidate pass, but its onset-plus-pitch score remains between pYIN and CREPE.

### Representative Cases

High-quality or differentiating cases for the review UI:

- `F04_0262_0001_1`: pYIN 22.22%, CREPE 35.71%, Basic Pitch 20.69%; strongest shared case and a clear CREPE win.
- `F04_0320_0002_1_D`: pYIN 0%, CREPE 16.67%, Basic Pitch 5.00%; CREPE-specific recovery.
- `F04_0320_0001_2_D`: pYIN 0%, CREPE 15.79%, Basic Pitch 10.26%; useful cross-pipeline recovery comparison.
- `F03_0348_0001_2_D`: pYIN 10.81%, CREPE 5.56%, Basic Pitch 0%; pYIN counterexample.
- `F04_0161_0001_1_D`: pYIN 4.76%, CREPE 0%, Basic Pitch 0%; pYIN-specific preservation case.
- `F01_0191_0001_2_D`: all onset-plus-pitch F1 values 0 with low frame accuracy; representative hard case.

The lowest-score population is large because exact 50 ms onset agreement is uncommon. Ranking should therefore combine note F1, frame accuracy, and failure bucket rather than treating every zero-F1 example as equivalent.

## Runtime And Memory

Environment:

- Apple M1 Pro, 8 logical CPUs, 16 GB RAM
- Docker Linux/aarch64
- Python 3.11.16
- librosa 0.11.0, NumPy 1.26.4, pretty-midi 0.2.11.post0
- torch 2.9.1, torchcrepe 0.0.24, Basic Pitch 0.4.0, mir_eval 0.8.2

| Pipeline | Workers | Real-time factor | p50 wall/item | p95 wall/item | Process max RSS |
|---|---:|---:|---:|---:|---:|
| pYIN | 4 | 0.83x | 12.02 s | 20.35 s | 0.87 GB |
| CREPE | 2 | 2.79x | 40.11 s | 70.14 s | 4.04 GB |
| Basic Pitch | 1 | **0.09x** | **1.11 s** | **1.68 s** | 1.09 GB |

Wall times are per-item elapsed times measured under the stated concurrent workload. Real-time factor sums those item times; it is useful for relative pipeline cost but is not end-to-end batch makespan. RSS is process high-water memory, not isolated per-recording memory. Per-item CPU fields are process-wide and overlap under threaded execution, so they must not be summed for cross-pipeline comparisons. CREPE is approximately 3.35 times pYIN's real-time factor and 4.6 times its observed process RSS in these runs.

## Review Tool

The read-only page is available at:

```text
/evaluation/humtrans
```

It is local-only and disabled by default. Start it explicitly with `ENABLE_HUMTRANS_REVIEW=1 docker compose up`; the backend port is bound to `127.0.0.1`.

It provides:

- validation-only summary cards for pYIN, CREPE, and Basic Pitch
- filtering by pipeline and failure bucket
- ranking by worst onset-plus-pitch F1, runtime, or key
- original-audio playback
- reference and estimate note overlays
- pYIN and CREPE contour overlays
- per-pipeline metrics, failures, and runtime

The baseline review API serves existing artifacts only. The later VALID-only human-audit endpoints can persist independent judgments only for the fixed audit manifest; neither surface permits TEST access.

## Reusable Infrastructure

POC #1.6 adds:

- `backend/app/humtrans_dataset.py`: pinned filesystem adapter, split guards, MIDI normalization, and integrity validation
- `backend/app/humtrans_metrics.py`: transparent note/frame metrics, behavior slices, and failure buckets
- `backend/app/humtrans_benchmark.py`: resumable CLI runner, atomic gzip artifacts, deterministic sampling, and grouped aggregation
- `backend/app/humtrans_review.py`: bounded VALID-only review and fixed-manifest audit API
- `frontend/app/evaluation/humtrans/`: validation review UI
- `scripts/setup_humtrans.sh`: pinned download, checksum, extraction, and validation workflow

Each per-item artifact is written atomically and skipped on restart unless `--overwrite` is supplied. Failures are recorded per item without aborting the batch. Aggregate output separates split/pipeline groups and records the sample algorithm and seed.

## Limitations

- This run covers 128/765 validation recordings, not the entire split.
- The deterministic hash sample is label-independent but not explicitly stratified; observed sex and speaker-group coverage is nevertheless broad.
- Train was not evaluated because no tuning was performed. TEST inference and scoring were not run; however, an early integrity-only pass parsed TEST MIDI before the permanent boundary was enforced.
- HumTrans MIDI represents score timing that may precede hummed attacks. No global time alignment was applied.
- Unlike the official scorer, this benchmark does not search for a favorable global octave shift.
- Frame metrics are based on cleaned note activity and retained contours, not every raw extractor frame.
- Failure buckets are heuristic, non-exclusive recording tags and do not replace event-level audit.
- Basic Pitch is evaluated after the existing monophonic candidate heuristic, not as raw polyphonic output.
- The completed follow-up audit is documented in `docs/POC_1_6_2_HUMTRANS_HUMAN_AUDIT.md`. It found plausible alignment in 16/20 cases, but every pYIN and CREPE melody was judged `BAD`, so it could not validate a metric-to-human-quality correlation.
- Runtime results are specific to the stated CPU-only Docker environment and worker counts.
- The CC BY-NC 4.0 license prevents assuming commercial training suitability.

## Readiness Gates

### pYIN dataset-level quality

Not established. pYIN has the lowest onset-plus-pitch F1, highest voiced false-negative rate, and strongest under-segmentation. It remains production only because prior control-protection evidence favors it and this benchmark does not identify a safe replacement.

### CREPE readiness

Not established. CREPE gives the strongest overall and fast-note baseline, but the absolute scores remain low, false-positive voicing and unstable contours increase, and runtime/memory cost is high. This does not justify shipping CREPE as the primary extractor.

### Basic Pitch readiness

Not established. Basic Pitch is fast and has low fragmentation after monophonic selection, but does not outperform CREPE overall or pYIN on repeated notes. It remains diagnostic.

### Next evidence required

Use TRAIN for development and VALID for selection to test narrowly scoped changes:

1. Characterize the score-onset versus audible-attack offset without changing references or using TEST.
2. Tune reference-independent activity and contour-stability gates on TRAIN.
3. Evaluate targeted CREPE assistance for pYIN missing-voicing regions, especially fast notes and jumps.
4. Preserve pYIN repeated-note behavior and locked production/control invariants.
5. Repeat on the full validation split only after the candidate and metric definitions are frozen.
6. Run TEST inference and scoring once, only for the finalized candidate and predeclared gates.

## Recommendation

**PROCEED TO TARGETED DATASET-DRIVEN TUNING**

HumTrans establishes that the current production path is not dataset-level ready and that CREPE contains useful missing-pitch evidence, particularly for fast notes and jumps. It does not establish that CREPE or Basic Pitch should replace pYIN. The next step is a narrow TRAIN/VALID tuning phase around activity coverage, timing semantics, and reference-independent CREPE gating while production remains unchanged.

POC #1.6 DATASET BENCHMARK: COMPLETE
