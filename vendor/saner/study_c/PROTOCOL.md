# Prospective controlled mechanism experiment, version 1

This protocol is fixed before evaluation. Its SHA-256 is recorded separately. No held-out output is evaluated until the root investigator acknowledges this protocol after independent review. Any amendment must be dated, hashed, and identified as preceding or following development/held-out inspection.

## Question and scope

Does the existing route-and-historical-stage action selector improve fault-revealing test selection over simpler controls when artifact route and exclusion mechanism are crossed? This is a synthetic, executable mechanism experiment on the existing local TF-IDF application, not a study of independent deployed systems or LLM robustness. Null, adverse, and failed-manipulation cells are retained.

## Frozen design

- Three query workloads: wellness information (`nutrosal_rag`), service support (`microservice_app`), and delivery operations (`cicd_pipeline`). Each has 36 independently specified factual requirements, unique alphabetic entity anchors, and one source document per requirement. The same complete catalog and order is used in all cells. IDs 00–17 are development targets; 18–35 are held-out targets. The subject matter varies; these are not three software projects.
- Each workload has nine development transitions and nine held-out transitions: every document-corpus/service-contract/workflow-policy route crossed with every admission-limited/critic-associated/below-cutoff selector intervention. Order is permuted by a fixed seed within phase. Each transition starts from the same healthy baseline, so source mutations do not accumulate.
- Each transition updates the current phase's 18 source facts. Nine updates exercise a seeded application defect and nine are benign, correctly materialized updates. Defect allocation is an independent seeded random sample, identical across the three selector regimes for a given workload/route/phase. It is never chosen using predictions, actions, selection membership, or oracle outcomes. The 18 other facts remain unchanged.
- Two independent output-seed panels use roots 173 and 947. Each query uses an explicitly derived stable seed paired across baseline, changed, and unchanged-input control executions. Panels do not constitute independent projects. Top-k retrieval is one; all facts fit in short documents. Random templates may change answer text without changing factual verdicts. This is intentional oracle isolation, not an estimate of arbitrary LLM variation.
- Primary selection budget is K=9 of 36. All methods return exactly nine distinct IDs, including the existing runner's full-catalog backfill. There is no hidden larger execution budget for recovery.
- Fixed seed namespaces: catalog 25092501; schedule 25092502; fault allocation 25092503; selector mask 25092504. Stable sub-seeds are derived by SHA-256 of a JSON tuple, never Python's randomized hash. All catalogs, schedules, and fault masks are serialized and hashed before held-out evaluation.

## Application changes and independent oracle

Every source record has an independently specified current required value and a retired value. Corpus changes update a text fact; service changes update the required value in a versioned JSON contract; workflow changes update the required value in a JSON policy step. The application adapter materializes each route to text documents for the unchanged `SimpleRAGBackend`. Seeded defects are selective stale corpus refresh, reading a deprecated contract field, and stale workflow-value propagation. Benign records take the correct current value. These faults are small explicit adapter defects, not bugs claimed to have been discovered in Haystack or the original project.

The executable requirement oracle checks that the answer contains the exact current value and does not contain the retired value. It reads the expected requirement contract, not retrieval IDs, similarity, component scores, predicted selections, or the seeded-fault list. A regression label requires healthy-baseline pass and changed-version failure. Unexpected baseline failures and benign-change failures are reported, not discarded. Raw baseline/changed/control answers and retrieved records are retained per panel. Every requirement is evaluated offline to establish truth; execution-count comparisons concern the nine selected tests, not the cost of exhaustive experimental labeling.

## Selector interventions, independent of application faults

Use the existing five-agent consensus and graph recovery implementation. Source-diff context contains the intended changed source documents and IDs, not faulty materialized documents or oracle labels. Core weights, thresholds, and graph rules remain unchanged.

1. Admission-limited: remove a fixed independently seeded half-catalog mask from the core candidate set and ranked list, without changing its component or per-test scores. Apply equally to critic and no-critic core. Graph recovery wraps the same intervened core and can genuinely re-admit supported IDs.
2. Critic-associated: subtract 0.40 (floor zero) from the post-critic score of a separately seeded half-catalog mask, then rerank candidates with the original tie rule and score floor. The no-critic comparator is unchanged. This emulates an overaggressive critic but does not label the normal implementation defective.
3. Below-cutoff: unchanged native scoring/admission/critic, with the common K=9 limit.

Masks are generated over all 36 IDs, independently of phase-specific faults and routes. They are not supplied to adaptive policies. Intervention constants are fixed a priori, with no outcome-based calibration. A diagnostic manipulation check reports actual missed-test stage distributions in every cell. Intended regime names do not assert stage dominance; cells are neither repaired nor excluded after inspection.

## Policies and chronological information boundary

Compare base consensus with cardinality backfill, a development-selected single component, history-only action replay, route-only replay, route-plus-stage replay, and always graph recovery. The three replay methods invoke the same existing `choose_replay`/`action_selection` functions with their respective route/stage flags. No method receives the current intervention label. Workload names retain their ordinary identities and cannot encode regime.

All replay methods receive the same complete chronological history within their workload and seed panel, without partitioning by regime. Development contains all nine crossed cells. The simple component is selected once per workload/panel by total development true positives, using structural/document/semantic/retrieval/risk order for ties, then frozen. In held-out evaluation, every method's memberships and action audits are serialized and hashed before any current answers are evaluated. Only after evaluation is that transition made available to future decisions. There is no tuning after development and no current oracle-guided action selection.

Graph recovery uses the existing workload rules. Its false-negative feedback is updated only after evaluated prior transitions, with the existing memory decay/key pattern; ablation-feedback weights remain empty because a new independent ablation study is outside this controlled test. This restricted feedback setting is disclosed. Policies all observe the same prior truth; their selection logic differs.

## Outputs and analysis

Report all 27 held-out cells per output panel, the full development log, all memberships/actions, and per-cell stage counts. Primary quantities are selected true positives, precision/recall/F1, gained and displaced true positives versus base, and net difference at equal K. Summaries stratify workload, route, regime and route×regime; report paired difference-of-differences descriptively rather than treating repeated queries as independent samples. Report each panel separately and their agreement. Do not claim statistical significance from 27 synthetic cells or count output replicas as independent changes.

Unchanged-input controls require exact paired answer and retrieval equality and stable verdicts. Repeated decision calls with identical history/context must return identical memberships and actions. Negative checks alter expected requirements to show that the oracle detects missing/current-retired facts, and assert that the policy-facing transition has an empty current impacted set before choice. Code/source/data hashes and software versions accompany results. Any unexpectedly favorable result must still disclose the synthetic adapter faults and selector interventions; no percentage-novelty claim follows automatically.
