# Local repeated-onset uncertainty experiment

The local check detects the earlier failed attacks, but is too conservative and timing-sensitive to use as an automatic training mask. No labels, masks, training targets, decoder settings, or weights were changed.

## Diagnosis

In `F05_0429_0002_2_D`, the two held-out repeated onsets were at 8.571430 and 12.000002 seconds. The earlier global proposal moved both by +85 ms.

- First onset: energy attack at +129 ms relative to the original label; spectral peaks at +20.57 and +120.57 ms. Relative to the proposal, the energy attack is still +44 ms away, and two spectral candidates lie within 80 ms. The original nearby spectral attack is lost by the global shift.
- Second onset: energy attack at +144.62 ms and closest spectral attack at +142.00 ms relative to the original label. Both remain about 57–60 ms beyond the proposal.

The frozen local check abstains on both proposals. This diagnoses insufficient local evidence, not which timestamp is physically correct.

## Frozen check

For a proposed individual onset, require exactly one energy peak and one spectral peak within +/-80 ms. Each must be within 30 ms of the proposed onset, and the pair must agree within 20 ms. Abstain if another annotated onset lies within 60 ms, to avoid nearby notes claiming the same attack neighborhood. Missing evidence means uncertain, not absent or mislabeled.

Kept both acoustic extractors unchanged. Proposed residual shifts still come from the first/last-third energy estimates; the middle-third repeated notes are screened locally. Report all eligible proposals and, separately, those passing the previous regional/cross-cue gate. The local screen uses middle-region acoustic evidence directly: its support rate is a definition of screening coverage, not independently validated real-onset accuracy.

Frozen the rule, runner hashes, and recording selection before evaluation. Added known-time synthetic cases with new seeds 3701–3705 and reported +/-10 ms timestamp robustness on real accepted events. No tuning followed results.

## Fresh-recording audit

Selected 256 official VALID keys excluding saved fit/development/validation manifest keys and the previous 128-recording validation batch. Post-run audio-hash auditing found seven exact duplicates of earlier audio and seven additional within-batch duplicate files under different IDs. Excluded all 14 from the primary summary by retaining the first occurrence in the frozen selection order. No outcome-based filtering or replacement sampling occurred.

Primary results therefore cover **242 distinct fresh recordings**, of which 217 met reference/region eligibility and 130 contained eligible middle-third repeated notes. TEST was untouched. Freshness is established against the preceding 640-recording and 128-recording experiments, not all possible historical processing.

## Results

| Measure | All eligible proposals | Previous global gate also passes |
|---|---:|---:|
| Repeated events | 260 | 33 |
| Locally supported | 34 (13.1%) | 10 (30.3%) |
| Abstained | 226 (86.9%) | 23 (69.7%) |
| Supported at both -10 ms and +10 ms timestamp perturbations | 15/34 (44.1%) | 5/10 (50.0%) |

The previous global gate accepted 30 recordings in this fresh sample; 19 contained held-out repeated events. Only three original, unshifted repeated timestamps across the full fresh sample meet the local screen. That does not mean the other original labels are wrong: these detectors can miss valid acoustic attacks.

The synthetic tests make that limitation concrete:

| Known-time profile | Correct attack timestamps supported |
|---|---:|
| Clean detached | 10/30 |
| Repeated attacks | 18/30 |
| Vibrato | 6/30 |
| Breathy noise | 24/30 |
| Soft attacks | 1/30 |
| Mixed | 16/30 |

Across these six observable profiles, only **75/180 genuine attack timestamps (41.7%)** pass. All 25 unarticulated internal-note controls abstain. All 210 +80 ms perturbed timestamps across seven profiles abstain. These controls show conservative behavior, but rejection of genuine soft/vibrato attacks makes the rule unsuitable as a general-purpose truth filter. Shared synthetic generation limits transfer to real humming.

## Decision

Keep this as a diagnostic uncertainty report. Do not enable automatic relabeling, and do not simply discard every onset it rejects during training: that could preferentially remove genuine soft and vibrato attacks. Nor should rejected onsets be converted into negative targets.

A more useful next step is a small controlled training experiment with timing-tolerant onset supervision, preserving annotated repeated events and comparing against the existing target scheme. Any change must be evaluated for repeated-attack recall and extra boundaries. This experiment does not establish that such a loss will work; it establishes why further confidence-threshold filtering alone is a poor default.

## Artifacts and verification

`data/local-tests/local-onset-uncertainty-v1/` contains the frozen local rule and runner, `frozen-plan.json`, full unfiltered `report.json`, synthetic event results, failed-case evidence/replay, and source/input hashes. **Use `verification.json` for the deduplicated primary real-data summary**, not the unfiltered report summary. `duplicate-audio.json` identifies prior-audio duplicates; `verification.json` also lists within-batch exclusions.

`verify_results.py` reproduces deduplication and checks frozen hashes, unique keys, decision consistency, and jitter-result consistency. Numerical contract controls exercise missing, ambiguous, disagreeing, distant, and agreeing cue patterns. The failed-case replay exercises the actual local decision function on saved acoustic evidence. Known-time controls evaluate detector behavior independently of real annotations.

Offline Docker execution completed successfully with application and dataset mounted read-only. Before/after hashes verified all 256 audio/MIDI pairs and protected source/manifests. An initial diagnostic filename collided with Python's `inspect` module; it was renamed to `diagnose_case.py` before successful execution. No production code changes or data writes occurred.

Reproduce the frozen evaluation from the repository root:

```sh
docker run --rm --network none -e PYTHONPATH=/app -e PYTHONDONTWRITEBYTECODE=1 \
  -e OPENBLAS_NUM_THREADS=2 \
  -v "$PWD/backend:/app:ro" \
  -v "$PWD/data/benchmarks/humtrans:/data:ro" \
  -v "$PWD/data/local-tests/local-onset-uncertainty-v1:/audit" \
  myproducer-poc:hum-song-pyin python /audit/run.py
python3 data/local-tests/local-onset-uncertainty-v1/verify_results.py
```
