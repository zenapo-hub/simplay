# POC #1.3 - Fast / Natural Melody Pipeline Evaluation

Date: 2026-09-20

## Safety Lock

- Production remains pYIN + Cleaner v2.
- The Basic Pitch monophonic output is experimental and is not routed into production.
- No pitch is synthesized from the reference, harmony, or melodic context.
- POC #3 remains unstarted.

## Dataset

The current persisted microphone dataset contains 32 natural user recordings across 11 references.

| Category | Recordings | Production average | Basic candidate average | Production symbolic wins | Basic symbolic wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fast | 3 | 71.9% | 81.3% | 1 | 2 |
| Jumps | 6 | 66.0% | 65.2% | 4 | 1 |
| Repeated | 4 | 80.6% | 61.4% | 4 | 0 |
| Sustained control | 3 | 93.4% | 74.0% | 3 | 0 |
| Stepwise | 7 | 76.5% | 54.6% | 7 | 0 |
| Direction | 3 | 85.1% | 67.7% | 3 | 0 |
| Duration | 3 | 90.3% | 80.4% | 2 | 1 |
| Returning | 3 | 98.9% | 69.4% | 3 | 0 |

Only three fast recordings exist. This is not enough evidence for a fast-path routing decision. Pipeline Listening includes a lightweight Record, Listen, Next flow prioritizing fast steps, fast jumps, fast repeats, and sustained controls. The initial collection target is at least eight fast takes and four sustained controls. New recordings use the existing immutable recording, analysis, and evaluation storage.

## Experimental Basic Pitch Candidate

The candidate is not raw Basic Pitch playback. It:

1. Rejects events shorter than 40 ms.
2. Groups near-simultaneous attacks within 60 ms.
3. Selects one emitted event using pitch continuity and a lower-fundamental preference for simultaneous harmonic layers.
4. Merges only adjacent same-pitch Basic Pitch fragments separated by at most 60 ms.
5. Trims overlaps at the next selected attack.
6. Validates a strictly monophonic timeline.

Every candidate pitch and onset originates in a persisted Basic Pitch event. The selector does not use the reference melody and does not invent missing notes.

## Technical Findings

The symbolic results support the observation as a hypothesis: the Basic Pitch candidate scores higher on two of three fast recordings, and its mean fast score is 9.4 points higher. This pattern does not generalize to the existing controls. Production wins all sustained, repeated, returning, direction, and stepwise groups in aggregate.

For the three fast recordings:

- `c688e5f0...`: production 98.7%, Basic candidate 99.0%; Basic removes one overlapping harmonic and retains six notes.
- `c9fb60dd...`: production 71.1%, Basic candidate 70.4%; both remain poor, with pYIN confidence gaps and Basic Pitch harmonic/polyphonic evidence.
- `053be030...`: production 45.8%, Basic candidate 74.6%; Basic has higher activity coverage, while pYIN retains only two notes.

First-stage diagnostic classifications among symbolic results below 85%:

- Production: 5 `PYIN_CONFIDENCE_CLIPPING`, 3 `PYIN_PITCH_MISSING`, 7 `PYIN_SEGMENTATION`.
- Basic candidate: 17 `BASIC_PITCH_HARMONIC`, 7 `BASIC_PITCH_FRAGMENTATION`, 2 `BASIC_PITCH_WRONG_MELODY_LINE`.

These labels identify the first measurable limitation in each pipeline. They are diagnostic, not listening winners.

## Listening Results

No POC #1.3 listening judgments have been recorded yet.

| Result | Count |
| --- | ---: |
| A better | 0 |
| B better | 0 |
| Same | 0 |
| Neither is good enough | 0 |

The local Pipeline Listening page persists one latest judgment per recording while retaining immutable judgment history on disk.

## Routing Signals

The evaluation records note density, onset density, average note duration, pYIN confidence continuity, pYIN gap ratio, raw Basic Pitch polyphony ratio, Basic Pitch harmonic density, and phrase activity coverage. No routing rule is implemented. A reliable rule must predict listening preference without using the reference or knowing the correct answer.

## Architecture Assessment

### Option A - pYIN + Cleaner only

- Best existing evidence across slow/stable, repeated, returning, and stepwise recordings.
- Strictly monophonic and deterministic.
- Known weakness: confidence clipping and missing stable pitch evidence on dense phrases.
- Lowest implementation and regression risk.

### Option B - Basic Pitch fast path

- Promising symbolic recall on two of three fast recordings.
- Better activity coverage in the weakest fast repro.
- High artifact risk: harmonic evidence is the first Basic Pitch limitation in 17 low-scoring recordings.
- Fast-only routing is not yet supported by listening evidence or enough natural fast samples.

### Option C - Hybrid secondary signal

- Could retain conservative pYIN pitch identity while using Basic Pitch attacks/activity as secondary evidence.
- Directly targets confidence-clipped boundaries without importing unsupported harmonics.
- More complex and currently unproven; should only be tested after listening identifies consistent timing wins.

## Current Decision

Architecture decision: **INSUFFICIENT EVIDENCE**.

Product status: **POC #1 NATURAL FAST MELODY FIDELITY: FAIL**.

The next evidence gate is persisted Original/A/B listening across multiple additional natural fast takes and sustained/repeated/jump controls. Production remains pYIN + Cleaner v2 until that gate demonstrates a reproducible product-level improvement.
