# POC #1.6.2: HumTrans Human Audit

## Decision

**INSUFFICIENT EVIDENCE** to promote evaluation-aligned onset metrics, timing-tolerant identity metrics, pYIN, or CREPE as a human-validated tuning gate.

The completed VALID-only audit supports that the evaluation-aligned reference overlay is usually plausible to a listener. It does not establish that any recorded metric tracks human melody quality: every reviewed pYIN and CREPE rendering was judged `BAD`, leaving no human-quality variation from which to calculate a correlation. Production remains `pYIN + Cleaner v2`; no inference, Cleaner, extractor, or production behavior changed. POC #3 remains unstarted.

## Scope And Evidence

- Source: `data/benchmarks/humtrans/results/audit_set.json`
- Judgments: `data/benchmarks/humtrans/results/human_audit_judgments.json`
- Split: VALID only; no TRAIN or TEST access, scoring, ranking, tuning, review, or persistence
- Cases: 20 deterministic recordings, ten female and ten male, spanning all ten speaker groups and four cases each for fast, slow, repeated, large-jump, and sustained phrases
- Pipelines reviewed: unchanged pYIN and CREPE benchmark artifacts
- Review outcome endpoint: `GET /evaluation/humtrans/audit/correlation`

## Human Results

| Judgment | Count | Rate |
| --- | ---: | ---: |
| Alignment good | 16 | 80% |
| Alignment unsure | 4 | 20% |
| Alignment too early, too late, or clearly wrong | 0 | 0% |
| pYIN melody `BAD` | 20 / 20 | 100% |
| CREPE melody `BAD` | 20 / 20 | 100% |

The three reviewed shifts at or near the configured search boundary were all judged alignment-good:

| Case | Reference shift | Alignment judgment |
| --- | ---: | --- |
| `F02_0191_0001_1_D` | +750 ms | Good |
| `M02_0089_0002_2` | +750 ms | Good |
| `F02_0161_0002_2_D` | +700 ms | Good |

This is positive evidence for the appearance of the evaluation overlay in these cases. It does not validate the bounded global-shift model for the full 128-recording sample, where 27.3% of shifts exceed 500 ms and the P90 reaches the +750 ms search limit.

## Metric Interpretation

The correlation endpoint reports `status: complete`, with all 20 alignment and pipeline judgments present. Its Spearman correlations for aligned onset-plus-pitch F1, ordered-pitch F1, interval similarity, pitch recall ignoring timing, missing notes, and extra notes are all undefined (`null`) for both pipelines.

This is expected, not an endpoint failure: all 20 human melody scores are zero (`BAD`), so their rank variance is zero. Consequently, the audit cannot show that a higher aligned score, timing-free identity score, or lower error count corresponds to better human-perceived melody quality.

The uniform `BAD` outcome is itself decision-bearing. It confirms that neither current benchmark rendering is perceptually acceptable across this deliberately varied audit set, even where alignment is judged plausible. It does not establish which extractor is closer, because the rating scale did not discriminate between them in this sample.

## Consequences

1. Keep RAW and evaluation-aligned scores explicitly separate. Alignment remains an evaluation diagnostic only.
2. Do not promote aligned onset-plus-pitch F1, ordered-pitch F1, interval similarity, or any single error count to a primary tuning gate based on this audit.
3. Do not change production pYIN, Cleaner v2, or promote CREPE from this evidence.
4. Preserve the POC #1.6 conclusion to pursue only narrowly scoped, reference-independent TRAIN/VALID experiments around activity coverage and contour stability. Candidate acceptance must predeclare a richer listening scale that can distinguish quality before metric correlation is claimed.
5. Do not use TEST until a finalized candidate and predeclared gates exist.

POC #1.6.2 HUMAN AUDIT: COMPLETE
