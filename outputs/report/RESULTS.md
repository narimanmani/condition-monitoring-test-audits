# Timed regression test-selection results

## Scope and reproducibility

Archived SANER Study C reproduced exactly in 276 summary rows. The new run contains 228 version pairs and 2 timing repetitions. Validated 3,990 decisions, including chronology and oracle agreement.

The document study uses generated version pairs on the SANER TF-IDF backend. The monitoring case uses an authored offline alarm workflow and real MetroPT-3 recordings. All study software defects are seeded. Equipment failure reports locate input windows only.

## Detection and cost

Counts sum distinct revealed defects per software change and average over the two timing repetitions. The same defect instance caught by several tests in one change counts once. Checkpoint runs have no audit reserve. Ordinary runs charge selection, tests, and audits.

| Subject | Policy | Checkpoint detections | Ordinary detections incl. audits | Audits run | Mean audit ms/change | Median ordinary ms | Budget overruns |
|---|---|---:|---:|---:|---:|---:|---:|
| document | SANER scoring | 137 | 452 | 0 | 0.000 | 14.589 | 37 |
| document | Recent failure + duration | 113 | 373 | 0 | 0.000 | 14.382 | 26 |
| document | Greedy artifact coverage | 130 | 415.5 | 0 | 0.000 | 14.353 | 26 |
| document | Selected-only feedback | 118 | 386 | 0 | 0.000 | 14.551 | 34 |
| document | Uniform audits | 115 | 349 | 190 | 0.701 | 12.005 | 2 |
| document | Disagreement audits | 118 | 359 | 189.5 | 0.606 | 11.909 | 2.5 |
| document | Disagreement + exclusion location | 116.5 | 351 | 190 | 0.600 | 11.873 | 2 |
| monitoring | SANER scoring | 22.5 | 78 | 0 | 0.000 | 21.255 | 15 |
| monitoring | Recent failure + duration | 22 | 71.5 | 0 | 0.000 | 21.227 | 15.5 |
| monitoring | Greedy artifact coverage | 23 | 79 | 0 | 0.000 | 21.187 | 14 |
| monitoring | Selected-only feedback | 22 | 74 | 0 | 0.000 | 21.211 | 15.5 |
| monitoring | Uniform audits | 22.5 | 68.5 | 36 | 1.466 | 18.293 | 0 |
| monitoring | Disagreement audits | 22 | 71 | 36 | 1.586 | 18.358 | 0 |
| monitoring | Disagreement + exclusion location | 22 | 71 | 35.5 | 1.503 | 18.407 | 0.5 |

## Primary comparison

Disagreement audits minus uniform audits on later document checkpoints: mean +0.250 detected software defects per generated history (95% block bootstrap interval -0.375 to +0.750; 12 generated histories on one backend). Total checkpoint contrasts by timing repetition: +5, +1. The frozen practical target was +1 per history.

Across ordinary document runs, disagreement audits minus uniform audits: +10 detected defects per repetition. Adding the exclusion-location restriction changed the later checkpoint total by -1.5 defects per repetition.

The block interval describes the generated sequence design and timing repetitions. The monitoring windows are descriptive case results.

## Oracle coverage

| Subject | Version pairs | Seeded defects | Revealed defects |
|---|---:|---:|---:|
| document | 192 | 468 | 468 |
| monitoring | 36 | 90 | 87 |

## Monitoring walkthrough

monitoring-evaluation-may-01, test rulebb-1, uses the comparison segment for the may incident cohort. This test's first recorded sample was 2020-05-23 01:10:54. The expected field was TP3. The changed software used DV_pressure. The reference test passed. The expected output included 8 alarms and the changed output contained 1 alarms. The full alarm records and method outcomes are in the accompanying JSON report and oracle log.

## Boundaries

The experiment is an offline post-build serial test-stage simulation with measured ranking and test execution. It does not measure deployment, live fault diagnosis, or deployment-wide CI savings. Estimated test durations are fixed from development; actual tests that miss the deadline are logged and withheld from feedback. The time comparison excludes shared fixture construction and exhaustive oracle scoring, both logged separately.

## Audit time utilization

Both audit policies receive the same allocated audit time and can run one audit per change. The allocated time can exceed the cost of that one audit. The policy does not reassign the unused audit allocation to primary tests. Ordinary-run differences therefore describe this fixed-reserve implementation. The later audit-free checkpoint is the prespecified learning comparison.
