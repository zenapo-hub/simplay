# Longer onset training with development evaluation

2026-12-01: the training improvement did not transfer to the separate development recordings. The fixed 200-epoch candidate failed all three quality criteria and was not promoted.

## Controlled run

Used the same cached 16 TRAIN-fit and eight TRAIN-dev recordings as the previous comparisons. Recording keys were checked for disjointness. Only TRAIN-fit contributed gradients. These development recordings have been inspected in earlier experiments, so this is development evidence, not an untouched final test. No official VALID/TEST data was used.

The original temporal-convolution onset head was trained from the same checkpoint initialization for 200 fixed epochs (3,200 recording updates). Encoder, GRU, and pitch logits stayed frozen. Corrected single-frame targets, ordinary weighted BCE with positive weight 10, loss multiplier 0.5, Adam learning rate 0.001, gradient clipping 1, seed 1701, and decoder settings were unchanged. No acoustic feature additions, loss balancing, threshold tuning, or development-based checkpoint selection were used.

Evaluations were recorded at epochs 0, 5, 25, 50, 100, and 200. The epoch-five head exactly reproduced the previous baseline weights. The predefined comparison was epoch 200 against epoch 5: improve exact-pitch repeated-boundary matches within 30 ms, do not increase unmatched estimated boundaries, and do not reduce ordered-pitch F1.

## Results

| Development metric | Epoch 5 | Epoch 200 |
| --- | ---: | ---: |
| Repeated attacks detected by onset peaks, 30 ms | 3/24 | 3/24 |
| Repeated notes with correct pitch, 30 ms | 3/24 | 3/24 |
| Repeated notes with correct pitch, 100 ms | 5/24 | 5/24 |
| Unmatched estimated note boundaries | 269 | 272 |
| Mean ordered-pitch F1 | 69.02% | 67.82% |
| Mean weighted onset BCE | 0.4631 | 2.0981 |

Training-subset onset-only repeated matches improved from 8/46 to 29/46, while training loss fell from 0.4134 to 0.1549. Development loss rose and repeated-onset accuracy stayed flat. This is evidence of overfitting on this small training sample. It does not prove that a larger or more diverse training set would fail.

Intermediate development exact-pitch repeated matches were 2/24 at epoch 25, 2/24 at epoch 50, and 3/24 at epoch 100. None improved on the five-epoch baseline. The final development decoder emitted 322 notes against 246 references; unmatched boundaries include pitch and timing errors, not just excess splits.

The tiny-subset memorization result remains valid: this head can learn some repeated attacks. The present result shows that simply extending this 16-recording training run does not solve transfer. A useful next experiment would increase training-recording diversity under a fixed compute budget, compare against this baseline, and preserve separate onset-only and exact-pitch evaluation. Any such experiment should retain the same quality protections and avoid selecting a model based only on training loss. It has not been run here.

## Evidence and reproduction

Artifacts are in `data/local-tests/longer-onset-v1/`: script, metric implementation, per-event fit/development results, all six diagnostic checkpoints, and SHA-256 provenance. Validation checked finite losses throughout, disjoint recording keys, exact epoch-five baseline reproduction, all scheduled evaluations, and Python syntax. Production code and weights were unchanged.

To reproduce using the existing `myproducer-poc:hum-song-pyin` Docker image, mount `backend` read-only at `/app`, `data/local-tests/repeated-onsets-v1` read-only at `/previous`, and a copy of the artifact directory writable at `/audit`; set `PYTHONPATH=/app`, disable networking, and run `python /audit/run.py`. Use a copy to preserve the original results. No user recordings or manual ratings are needed.
