# Remaining learned-decoder boundary diagnosis

2026-12-01. Read-only diagnosis of the current `onset-protected-stability/3` decoder on the unchanged 128 TRAIN-dev recordings, using the frozen original temporal checkpoint and cached logits. No training, decoding changes, threshold tuning, or relabeling occurred.

## What the counts mean

The decoder emits 5,461 notes against 3,342 references: a net excess of 2,119. At the strict 30 ms, exact-pitch matching rule, 884 estimated boundaries match and 4,577 do not. Those 4,577 are **not all false splits**: timing and pitch mistakes also cause unmatched boundaries.

Each emitted boundary was attributed from adjacent decoded notes: first voiced event, restart after a gap, same-pitch contiguous onset split, or contiguous pitch change. These disjoint trigger categories sum exactly to the emitted timeline. Annotation-based evidence below is less certain than this mechanical attribution.

| Trigger | All emitted boundaries | Unmatched at 30 ms | Share of unmatched |
| --- | ---: | ---: | ---: |
| Pitch change | 2,736 | 2,322 | 50.7% |
| Same-pitch onset split | 2,092 | 1,720 | 37.6% |
| Restart after a voicing gap | 505 | 433 | 9.5% |
| First voiced note | 128 | 102 | 2.2% |

On the 37 screen-passed recordings, the pattern remains: 615 unmatched pitch changes, 351 onset splits, 139 gap restarts, and 26 first notes. Thus the ranking is not explained solely by flagged alignment.

## Pitch changes: predominantly longer errors, not tiny glitches

Of the 2,322 unmatched pitch-change boundaries, 1,880 enter raw pitch runs longer than 100 ms, 435 enter runs of 30–100 ms, and seven enter shorter onset-protected runs. The median raw run duration is 320 ms. Two-thirds of unmatched pitch transitions move by only one or two semitones, but small musical intervals can also be genuine notes.

For stronger reference evidence, this audit looks at boundaries more than 100 ms from both edges of an annotated note. There are 972 unmatched pitch-change boundaries in those interiors. Of these, 636 have a pitch different from the active annotation, and 327 specifically leave the correct previous pitch for a different pitch. Of those 327, 262 enter runs longer than 100 ms, and 217 move by one or two semitones. Only 24 unmatched transitions satisfy the narrower pattern of leaving the annotated pitch and returning to it within 100 ms.

The screen-passed subset still contains 104 transitions leaving the correct pitch inside a reference note; 79 enter runs longer than 100 ms. This supports testing the evidence required to change an established pitch, not simply increasing the short-run duration filter. A longer fixed filter risks deleting genuine short notes while leaving many of these errors untouched.

## Onset splits: a separate substantial target

Of 1,720 unmatched same-pitch onset splits, 631 fall more than 100 ms inside an annotated note. In 339 cases the decoded pitch also matches that sustained reference pitch; 50 of these cases occur in the screen-passed subset. These are concrete candidates for false repeated attacks, subject to annotation uncertainty.

Another 384 onset splits unmatched at 30 ms are matched at the wider 100 ms tolerance. They should not automatically be suppressed as false attacks. Confidence-aware onset validation is a useful separate experiment, but raising the onset threshold globally could remove real repeated notes.

## Voicing gaps: lower priority

There are 433 unmatched gap restarts. Only five meet all of these narrower conditions: the gap is at most 60 ms, both decoded notes have the same pitch, and one matching reference note spans the gap. None of those five is in the screen-passed subset. This provides little support for broad short-gap bridging as the next fix.

## Timing and annotation uncertainty

Across all triggers, 902 boundaries unmatched at 30 ms become matched in the separate 100 ms matching result. Another diagnostic finds 521 unmatched exact-pitch boundaries with a timing-only match at 30 ms. These sets overlap and must not be added. One-to-one matching can also reassign pairs when tolerance changes.

Interior-reference evidence assumes the annotation is correct; screening does not establish that as ground truth. The model may sometimes identify a real articulation absent from MIDI. The categories therefore identify investigation targets, not automatically removable notes. The development set has been inspected repeatedly and is not an independent test set.

## Recommended next experiment

Test a confidence-based pitch-change rule: require stronger pitch evidence before abandoning an established pitch when there is no onset support, while protecting onset-supported transitions and repeated attacks. Keep the current 30 ms rule and references fixed. Evaluate losses of previously correct individual repeated events, genuine pitch transitions, melody F1, and unmatched boundaries; do not accept an apparent gain produced only by emitting fewer notes.

Onset validation is the next separate target if pitch-transition evidence does not give a useful improvement. This audit implemented neither change.

## Evidence and reproduction

`data/local-tests/boundary-diagnosis-v1/` contains the script, per-boundary trigger and reference evidence, original-run durations, pitch intervals, per-recording totals, confidence-group summaries, execution log, and provenance. Assertions reproduce the previous stability experiment's decoded, matched, and unmatched counts in every group. Each emitted boundary has exactly one trigger category.

Run `python /audit/run.py` in the existing `myproducer-poc:hum-song-pyin` image with networking disabled and `PYTHONPATH=/app`. Mount `backend` read-only at `/app`, `cleaner-onsets-v1` read-only at `/cache`, `stable-decoder-v1` read-only at `/previous`, and a copy of this artifact directory writable at `/audit`. No source labels or model weights are written.
