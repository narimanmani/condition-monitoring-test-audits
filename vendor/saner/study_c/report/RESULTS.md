# Controlled crossed-mechanism experiment

The added historical stage condition did **not** improve fault revelation in this trial: route-plus-stage found 110 fault instances, equal to the base, and fewer than route-only (116), history-only/always-recovery (114), and the development-selected structural component (117). No policy or generator was retuned after observing these outcomes.

## Design and information boundary

Three synthetic query workloads each contain 36 exact-valued requirements. Every workload runs nine development and nine subsequent evaluation transitions crossing three real source-artifact formats (TXT corpus, JSON service contract, JSON workflow policy) with three independently seeded selector interventions. Each transition mutates 18 facts, with nine independent seeded adapter faults and nine benign updates. A current-value/retired-value answer assertion defines truth. The actual existing `SimpleRAGBackend` produces every answer; the five-agent core, graph recovery and action replay implementations are imported from the frozen sources.

Development mutations use IDs 00–17 and evaluation mutations IDs 18–35. **All 36 healthy requirements are already executed during development**, so these are held-out mutation targets, not unseen test entities or independent systems. Following the first evaluation cell, prior confirmed outcomes of these targets enter common chronological history. This is prequential evaluation, with first occurrence/repetition separated below. Regime is hidden from every deployed policy; route is supplied from the correct artifact manifest, so automatic route recognition is not evaluated. Fault and selector masks use independent fixed namespaces.

All six methods choose nine tests before any current SUT outputs are executed or labels joined. History-only, route-only, and route-plus-stage receive exactly the same prior history. The best component is chosen from the nine development cells and frozen; structural wins the predetermined tie in all three workloads. Recovery feedback uses the actual nine-test base selection, original memory decay/keys, and no new ablation weights. Full evaluation of the catalog supplies later retrospective feedback and does not count as the nine-test deployment budget; this remains an offline evaluation assumption.

## Results per seed panel

| Method | TP / 243 | Recall | Gain | Displaced | Net vs base |
| --- | --- | --- | --- | --- | --- |
| Base consensus | 110 | 0.453 | 0 | 0 | 0 |
| Development-selected component | 117 | 0.481 | 73 | 66 | 7 |
| History only | 114 | 0.469 | 9 | 5 | 4 |
| Route only | 116 | 0.477 | 10 | 4 | 6 |
| Route + stage | 110 | 0.453 | 6 | 6 | 0 |
| Always recovery | 114 | 0.469 | 20 | 16 | 4 |

Every method has 243 selected slots and 243 fault instances across the 27 evaluation cells. Nine application-change/fault patterns (three workloads times three routes) are each evaluated under three selector regimes; these are not 27 independent application changes. Thus micro precision, recall and F1 coincide here; this equality is a property of the balanced fixture. Both output panels yield exactly the same table and memberships. The panel seeds alter 2070/2916 compared answer strings, with zero regression-verdict differences. This demonstrates template-invariant oracle outcomes in this fixture, not broad nondeterministic-model robustness. Do not pool the two panels into 54 independent changes.

Stage-conditioned actions include {'no_change': 15, 'preserve_structural': 7, 'admission_expansion': 2, 'critic_restraint': 1, 'use_graph': 2}. Their six newly exposed faults are exactly offset by six displaced faults. Route-only's ten gains and four displacements produce a net six. The simpler structural baseline's higher result makes a general superiority claim for the complete adaptive method unsupported by this trial.

## Manipulation checks and stage interactions

| Intervention | Outside pool | Critic-associated | Below cutoff | Intended dominant cells |
| --- | --- | --- | --- | --- |
| admission_limited | 47 | 0 | 0 | 9/9 |
| critic_associated | 0 | 15 | 27 | 3/9 |
| below_cutoff | 0 | 0 | 44 | 9/9 |

All 27 route×regime cells are retained, including the six critic-intervention cells where ordinary cutoff misses still dominate. The critic mechanism creates 15 critic-associated misses; it is not a pure critic-only treatment. Admission and cutoff interventions have their intended dominant stages in every cell. The fixed masks are not conditioned on which tests fail. Each route occurs under each regime within every workload, removing the prior route-equals-workload identity confound within this synthetic design.

`all_27_heldout_cells.csv` contains each cell, six policy TP counts, actual miss stages, action, gains and displacements. `route_regime_results.csv` contains all nine route×regime summaries; `execution_1/descriptive_interactions.csv` gives the prespecified route×regime paired difference-of-differences. These are descriptive controlled contrasts, not independent-project statistical inference. The stage intervention and artifact route do not imply corresponding current stage is known to the policy; the unchanged historical-stage rule can lag regime switches.

## First-exposure and repeated strata

| Stratum | Cells | Base consensus | Development-selected component | History only | Route only | Route + stage | Always recovery |
| --- | --- | --- | --- | --- | --- | --- | --- |
| First mutation of held-out targets | 3 | 10 | 14 | 10 | 12 | 10 | 10 |
| Subsequent transitions | 24 | 100 | 103 | 104 | 104 | 100 | 104 |
| First route fault pattern | 9 | 35 | 39 | 35 | 37 | 35 | 35 |
| Repeated route fault pattern | 18 | 75 | 78 | 79 | 79 | 75 | 79 |

Entries are TP counts; rows form two separate, overlapping stratifications and must not be summed across stratifications. First mutation has three cells (one per workload); first route pattern has nine. Prior labels for an entity may exist before its first occurrence under another route, so first route pattern is not a fresh entity holdout.

## Validation and reproducibility

Each complete execution contains 108 panel-specific cells (54 distinct development/evaluation scenarios) and 11,664 actual backend query executions: 36 requirements × baseline/changed/unchanged-control × 108. There are 0 baseline failures, 0 benign-change failures, 0 seeded faults not revealed, and 0 unchanged-input failures. All selected counts are exactly nine; repeated identical decision calls are equal. Baseline and unchanged-control answer strings, retrieved evidence and verdicts agree in every case.

A second complete execution independently rebuilds each backend and reruns all queries. It matches 540 per-cell files and 6 summary files with zero mismatches after excluding telemetry from raw-output equality. Vocabularies, IDF vectors and full chunk contents are hashed, alongside source code, seeds, schedules, catalogs, real route artifacts, requirements, memberships and chronological commit records. Exact environment versions are in `execution_1/environment.json` (Python 3.13.13, NumPy 2.4.6, scikit-learn 1.8.0). Protocol, two pre-output review amendments and the sole pre-output serialization correction are preserved.

## Claim boundary

This is new executable application-fault evidence with an independent oracle and a crossed route/regime diagnostic, not an additional independent industrial-system study. The adapter bugs and selector stresses are deliberately seeded; masks hide half the catalog or apply a 0.40 post-critic penalty. The tiny factual documents, one-document retrieval, known route labels, exact-valued oracle, shared healthy baseline, fixed workload tuning, retrospective full-suite feedback, and repeated targets limit generalization. It does not repair the archived proxy-label validity or demonstrate that natural critic errors behave like the imposed stress. It **falsifies an unconditional benefit claim for historical stage conditioning in this setting** and supports reporting it as a boundary result. No predetermined novelty percentage follows from adding this experiment.
