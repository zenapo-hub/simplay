# Hybrid Secondary Signal Listening Evaluation

## Scope

The completed dataset contains 53 persisted A/C judgments. This report focuses on the 13 fast recordings where `C · Hybrid Secondary Signal` differs from `A · Production pYIN + Cleaner v2`. The other 40 recordings are not evidence for or against the Hybrid because A and C are symbolically identical in those cases.

Production was not changed. Basic Pitch remained limited to attack/activity and repeated-boundary evidence; pYIN remained the sole pitch source.

## Changed Fast Recordings

| Judgment | Count | Rate |
|---|---:|---:|
| A better | 2 | 15.4% |
| C better | 0 | 0.0% |
| Same | 1 | 7.7% |
| Neither is good enough | 10 | 76.9% |

No changed recording favored C.

## Fast Subtypes

| Subtype | Changed | A better | C better | Same | Neither |
|---|---:|---:|---:|---:|---:|
| Quick Steps | 6 | 1 | 0 | 1 | 4 |
| Quick Jumps | 1 | 0 | 0 | 0 | 1 |
| Quick Repeats | 6 | 1 | 0 | 0 | 5 |

The Hybrid's strongest symbolic result was Quick Repeats: it removed four missing-note errors without adding an extra note. Listening did not validate that gain: none of the six changed Quick Repeats favored C, five were Neither, and one favored A.

## Root Cause

The root-cause grouping uses the detailed investigation rather than only the coarse production-stage label. In particular, `c688e5f0...` is the known confidence-clipping timing repro and `d60b9455...` is segmentation with usable pYIN evidence.

| Root cause | Changed | A better | C better | Same | Neither |
|---|---:|---:|---:|---:|---:|
| Confidence clipping | 5 | 0 | 0 | 1 | 4 |
| Segmentation | 1 | 0 | 0 | 0 | 1 |
| Repeated-onset | 6 | 1 | 0 | 0 | 5 |
| Other | 1 | 1 | 0 | 0 | 0 |

Basic Pitch boundary evidence did not perceptually solve any diagnosed root-cause group. The single Same result was the `c688e5f0...` confidence-clipping repro. It does not count as a rescue because C was not preferred over A.

## Perceptual Rescues And Regressions

Genuine perceptual rescues: **0 of 13**. A rescue requires `C_BETTER`; there were no such judgments.

Two recordings explicitly favored A and therefore became worse under C:

| Recording | Subtype | Root cause | Judgment |
|---|---|---|---|
| `019ef1c6-4e3f-4fbe-a05e-8ed0c36467af` | Quick Repeats | Repeated-onset | A better |
| `7dfdb1e2-2aad-46d5-a0f6-b9292efcf3ca` | Quick Steps | Other / no classified symbolic failure | A better |

Symbolic scores alone were misleading: six changed recordings improved symbolically, five declined, and two were unchanged, yet none favored C in listening.

## Neither Rate

For the same 13 C-delta recordings, the prior A/B listening gate produced 6 Neither judgments out of 13 (**46.2%**). The completed A/C gate produced 10 out of 13 (**76.9%**), an increase of **30.8 percentage points**.

The prior gate compared A with the Basic Pitch candidate rather than C, so this is a product-level before/after comparison, not a controlled comparison of identical alternatives. The directional result is nevertheless unambiguous because the direct A/C gate produced zero C wins.

Supporting views show the same deterioration:

| Scope | Before Hybrid | After Hybrid | Change |
|---|---:|---:|---:|
| 13 C-delta recordings | 6/13 (46.2%) | 10/13 (76.9%) | +30.8 pp |
| All 23 fast recordings | 14/23 (60.9%) | 20/23 (87.0%) | +26.1 pp |
| All 53 recordings | 31/53 (58.5%) | 34/53 (64.2%) | +5.7 pp |

Only the 13-recording comparison is decision-bearing because the remaining A/C outputs are identical.

## Safety Invariants

- Basic Pitch supplied no pitch identity. Every Hybrid pitch had independent pYIN support; the dataset reports zero pitch-identity changes.
- No control recording changed: 0 control changes.
- No extra-note regression occurred: 0 recordings increased `extra_notes`.
- No new polyphony was introduced. Hybrid output passes the strict monophonic timeline validator, and repeated-event changes split an existing pYIN-supported pitch rather than layering notes.
- The playback renderer did not change.
- Production remains `pYIN + Cleaner v2`; the Hybrid remains experimental and unpromoted.

## Locked Missing-pYIN-Pitch Cases

Nine fast recordings were locked out of scope because at least one required pitch identity had no independent pYIN support:

| Recording | Subtype | Production notes | Missing notes | A/C judgment |
|---|---|---:|---:|---|
| `7a010c32...` | Quick Repeats | 4 | 2 | Neither |
| `b30bbb5b...` | Quick Repeats | 0 | 6 | Neither |
| `f1873423...` | Quick Jumps | 4 | 2 | Neither |
| `32714d02...` | Quick Jumps | 3 | 3 | Neither |
| `4ec53531...` | Quick Jumps | 4 | 2 | Neither |
| `89cdcd01...` | Quick Jumps | 1 | 5 | Neither |
| `bd5426e5...` | Quick Jumps | 1 | 5 | Neither |
| `cac768a6...` | Quick Jumps | 2 | 4 | Neither |
| `ed4b43a6...` | Quick Steps | 5 | 1 | Neither |

Together these cases contain 30 missing-note errors. All nine received Neither in the A/C gate. Moving attacks or splitting an existing event cannot create a pitch that pYIN never supplied. Solving them with Basic Pitch pitch identities would violate the experiment's architecture and would reintroduce the octave, harmonic, fragmentation, and polyphony risks that the Hybrid was designed to exclude.

The locked failures remain the dominant unresolved fast-melody blocker, while the eligible Hybrid changes produced zero perceptual rescues. The next investigation should target pitch extraction, but POC #3 is not started by this decision.

NEXT BOTTLENECK: PITCH EXTRACTION
