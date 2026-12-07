# Implementation review clarification, amendment 02

This amendment precedes all SUT output evaluation. The first freeze manifest is retained as `frozen/manifest.pre_implementation_review.json`; no outcomes were generated under it.

- Graph false-negative feedback uses the actual cardinality-matched base selection of nine tests, retaining the original memory decay/key rules and confirmed-fault increment. The original native 40%-candidate selection can exceed nine, so using it would give feedback a different implicit budget.
- Save an evaluator-only transformation audit containing the full native artifact and the changed candidate/rank/score/selection fields for each intervened core. Native messages and explanations retained by the wrapper describe the pre-intervention calculation, not a newly produced native critic/admission trace. Neither masks nor regime identities are passed as policy route/domain fields.
- The route is supplied explicitly from the known changed-artifact manifest. This experiment tests route-conditioned selection with correct observed artifact type; it does not validate automatic route-classifier accuracy.
- Set and record `PYTHONHASHSEED=0` for every run, fixing legacy set traversal and tie explanations in addition to explicit catalog order. This is a reproducibility setting, not a selector parameter fit.
