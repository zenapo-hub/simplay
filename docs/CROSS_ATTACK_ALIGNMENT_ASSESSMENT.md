# Do real-humming alignment shifts transfer to separate attacks?

Yes, in aggregate: shifts estimated from one temporal portion improve agreement with independent acoustic attacks in the other portion. This is evidence for a recurring within-recording timing difference, but does not establish absolute annotation correctness or justify applying every confident proposal. No corrections were applied.

## Procedure

Used the same 640 TRAIN recordings and the unchanged energy candidate from the prior real assessment. Cached waveform attack times and reference onsets were reused only after verifying all original audio, MIDI, and alignment fingerprints. No new parameter tuning or model training occurred.

For each recording, split at the waveform midpoint. Remove reference onsets within 280 ms on either side of that boundary; partition detected attacks at the midpoint. The early and late fits therefore use disjoint annotations and disjoint detected attacks. The 280 ms guard covers the frozen 250 ms search and 30 ms matching tolerance. Require at least four eligible reference onsets in each half.

Estimate the residual shift using only early references and early detected attacks; evaluate it unchanged on late references and late attacks. Then reverse the direction. Compare one-to-one acoustic support within 30 ms with the existing alignment (zero residual). Evaluate repeated-pitch onsets separately on the held-out side, without choosing shifts from that held-out support.

638 recordings were eligible: 510 fit and all 128 development. Two fit recordings had insufficient onsets (`M05_0028_0004_1_D`, `M03_0006_0002_2_DD`). This produces 1,276 directional evaluations. The two directions from one recording are related, not independent statistical samples.

## Held-out support

Each eligible onset is evaluated once, using the shift fitted on the opposite half. Percentages are pooled onset counts, not averages of recording-level percentages.

| Scope | All onsets: existing → proposed | Repeated onsets: existing → proposed |
|---|---:|---:|
| All eligible recordings | 2,461/16,072 (15.3%) → 8,067/16,072 (50.2%) | 377/2,296 (16.4%) → 1,116/2,296 (48.6%) |
| Fit recordings | 15.4% → 50.5% | 16.4% → 49.0% |
| Development recordings | 458/3,101 (14.8%) → 1,519/3,101 (49.0%) | 72/435 (16.6%) → 204/435 (46.9%) |

Across all 1,276 directions, 1,026 improve overall held-out support, 122 tie, and 128 worsen. Both directions improve in 464/638 recordings (72.7%).

The fitting-half confidence rule accepts 864 directions, of which 748 improve, 56 tie, and 60 worsen (6.9%). Their held-out repeated support increases from 270/1,509 (17.9%) to 857/1,509 (56.8%). Nevertheless, repeated support worsens in 64 confident directions; repeated-note protection is not guaranteed by overall confidence. In the development group, 14/172 confident directions worsen overall support and 15 worsen repeated support.

## Agreement between independently fitted shifts

- Across all 638 recordings, early and late estimates agree within 20 ms in 388 (60.8%) and within 50 ms in 519 (81.3%). Median disagreement is 20 ms.
- Both halves are confident in 341 recordings. Of these, 256 (75.1%) agree within 20 ms and 331 (97.1%) within 50 ms. Median disagreement is 10 ms.
- Development shows the same pattern: 52/68 recordings with both halves confident agree within 20 ms; 64/68 within 50 ms.

The both-confident agreement figures are descriptive. They select on confidence from both halves and must not replace the fitting-half-only held-out evaluation above.

## Conclusion and next step

The earlier gain is not solely an artifact of fitting and scoring the same local attack candidates: it persists on disjoint temporal regions, including repeated attacks and the saved development group. A global timing adjustment captures useful structure for many recordings.

It still leaves roughly half the held-out onsets unsupported, and even confident fits sometimes harm the other half. Detected energy attacks are not verified physical onset truth. Both halves share the frozen detector's recording-wide energy normalization, and a systematic detector latency could transfer across halves just as an annotation offset would. These are acoustic alignment results, not learned-model accuracy improvements.

Keep labels unchanged. Next, examine the disagreement and repeated-note regression cases with an independent acoustic timing cue, while checking whether changes in volume or articulation explain regional shift differences. Any proposed acceptance rule needs a separate validation set; do not turn the observed 20/50 ms agreement counts into a tuned relabeling gate on these same recordings.

## Artifacts and verification

`data/local-tests/cross-attack-alignment-v1/` contains the isolated runner (`run.py`), fixed procedure (`plan.json`), per-recording bidirectional results (`report.json`), and hashes/verification evidence (`provenance.json`).

The runner passed numerical controls with known attacks: a +80 ms global shift transfers to held-out events, while a +80 ms first-half / -80 ms second-half discrepancy fails held-out matching as expected. This checks shift sign and prevents accidental refitting on the held-out labels. Additional checks verified split/exclusion accounting, support bounds, and directional summary totals for every result.

Offline Docker execution completed with exit code 0. Dataset, previous artifacts, frozen plan, and application source were mounted read-only. Before/after hashes verified all 1,920 audio/MIDI/alignment inputs and protected source/report files unchanged. The frozen candidate hash still matches `f6061de56393e4834dad5cb87ea41049e2284d2e43a859a65efd267e04936386`. No production code, annotations, decoder, or model weights changed.

Reproduce from repository root:

```sh
docker run --rm --network none -e PYTHONPATH=/app -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$PWD/backend:/app:ro" \
  -v "$PWD/data/benchmarks/humtrans:/data:ro" \
  -v "$PWD/data/local-tests/energy-alignment-v1:/frozen:ro" \
  -v "$PWD/data/local-tests/real-energy-alignment-v1:/previous:ro" \
  -v "$PWD/data/local-tests/cross-attack-alignment-v1:/audit" \
  myproducer-poc:hum-song-pyin python /audit/run.py
```
