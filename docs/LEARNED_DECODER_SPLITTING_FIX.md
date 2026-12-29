# Learned decoder onset splitting

Date: 2026-12-01

## Change

The learned transcriber's old decoder treated every local maximum above the
onset threshold as a potential repeated-note boundary. A flat activation could
therefore trigger every three frames (30 ms), and a ringing activation could
produce several notes from one attack.

Decoder `onset-regions/2` selects the strongest frame in each contiguous
above-threshold activation, choosing the earliest frame on ties. Existing
local-peak and refractory checks remain. Pitch transitions and silence are
unchanged. A new activation after a below-threshold dip can still produce a
repeated note. This changes decoding, not model weights or training targets.

Training checkpoints, evaluation metrics, and inference artifacts now identify
the effective decoder. Inference no longer labels newly generated notes with
the historical decoder settings copied from a checkpoint.

## Automated replay

The frozen temporal-onset-v7 best-joint checkpoint was replayed on its 128
TRAIN-dev recordings. Both decoders received identical cached logits. No
VALID or TEST audio or labels were accessed, and no checkpoint was overwritten.

| Measure | Before | After |
| --- | ---: | ---: |
| Reference note events | 3,342 | 3,342 |
| Decoded notes | 6,021 | 5,647 |
| Contiguous same-pitch splits | 2,459 | 2,085 |
| Mean ordered-pitch F1 | 59.93% | 61.13% |
| Matched pitch/onset boundaries | 875 | 860 |
| Unmatched estimated boundaries | 5,146 | 4,787 |
| Missed reference boundaries | 2,467 | 2,482 |
| Correctly matched repeated boundaries | 129 / 457 | 122 / 457 |

Boundary matching is one-to-one, greedy by absolute onset distance, with exact
MIDI pitch and a 30 ms tolerance. Ordered-pitch F1 uses the existing identity
metric. These are development metrics, not an independent generalization result.
Ordered-pitch F1 improved on 44 recordings, was unchanged on 84, and regressed
on none. This does not negate the timing and repeated-boundary losses above.

## Limitations and decision

This fixes duplicate triggering from broad activations, but does not solve the
model's overall segmentation problem. It removes 374 emitted notes (6.2%) and
improves ordered-pitch F1 by 1.20 percentage points, at the cost of 15 matched
boundaries, including seven repeated boundaries. A broad activation can contain
more than one true attack when the model fails to predict the separating dip.

Conservative prominence and nearby-peak suppression alternatives were also
measured on the same logits. They reduced splitting less and did not establish
a replacement without boundary tradeoffs. Pitch persistence was evaluated but
is not included in this change, so pitch and silence timing remain untouched.

The decoder is an explicitly versioned learned-model experiment. It is **not a
production promotion or a passed repeated-note protection gate**. The public
Hum Song pYIN path does not call this decoder. Further onset-model/label work
and held-out evaluation are needed before a quality or deployment claim.

## Verification and reproduction

- Two duplicate-activation regression cases fail on the saved original decoder
  and pass after the fix; a separate-attack control passes on both.
- The existing local-inference artifact test also exposes the original stale
  decoder metadata and passes after the fix.
- 56 focused tests pass across the learned transcriber, onset target accounting,
  frozen temporal accounting, onset timing audit, and monophonic timeline.

`data/local-tests/onset-regions-v2/comparison.json` contains per-recording results,
alternative-policy results, checkpoint/source hashes, and split provenance.
The same directory preserves `baseline.py`, `cache.py`, and `compare.py` used
for the replay. To reproduce in the existing backend Docker image, mount
`backend/app` read-only at `/app/app`, `data` read-only at `/app/data`, and a
writable copy of that evidence directory at `/audit`; set `PYTHONPATH=/app`.
Run `python /audit/cache.py`, then `python /audit/compare.py`. The first command
writes temporary `logits.pt`; the second recomputes the comparisons. Neither
command trains a model or uses a reference as an inference input.
