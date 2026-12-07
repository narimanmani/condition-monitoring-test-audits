"""Generate manuscript tables from the verified revision summaries."""

import argparse
from pathlib import Path

from revision_data import OUTPUT
from common import read_json

SUBJECTS = ("monitoring", "document")
NAMES = {"monitoring": "Alarm replay", "document": "Document queries"}
POLICIES = {
    "inherited": "Inherited ranking",
    "recent": "Recent failure",
    "greedy": "Greedy artifact coverage",
    "random": "Random",
    "duration": "Duration only",
    "full_suite": "Full suite, fixed order",
    "history_only": "Historical score only",
    "selected_only": "Selected-only feedback",
    "fixed_uniform": "Uniform, fixed reserve",
    "fixed_focused": "Focused, fixed reserve",
    "reclaim_uniform": "Uniform, reclaim",
    "reclaim_focused": "Focused, reclaim",
}
OLD = {"selected_only": "Selected-only", "uniform_audit": "Uniform", "focused_audit": "Focused"}


def num(value, digits=2):
    if value is None:
        return "--"
    text = f"{float(value):.{digits}f}"
    if digits:
        text = text.rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def signed(value, digits=2):
    return "$" + num(value, digits) + "$"


def interval(result, digits=2):
    return signed(result["mean"], digits) + r"\,[" + ", ".join(
        signed(n, digits) for n in result["interval_95"]
    ) + "]"


def table(out, name, caption, spec, header, rows, size=r"\small", wide=False, position="!htbp"):
    header_text = "\\\\\n".join(header)
    row_text = "\\\\\n".join(" & ".join(str(x) for x in row) for row in rows)
    left = "\\begin{adjustwidth}{-\\extralength}{0cm}\n" if wide else ""
    right = "\\end{adjustwidth}\n" if wide else ""
    (out / (name + ".tex")).write_text(
        f"\\begin{{table}}[{position}]\n"
        f"\\caption{{{caption}}}\n\\label{{tab:{name}}}\n{left}\\centering\n{size}\n"
        "\\setlength{\\tabcolsep}{3.5pt}\n"
        f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{header_text}\\\\\n\\midrule\n"
        f"{row_text}\\\\\n\\bottomrule\n\\end{{tabular}}\n{right}\\end{{table}}\n",
        encoding="utf-8",
    )


def wall_tables(out, wall):
    table(
        out, "wall",
        "Distinct seeded software defects detected by the deadline, averaged over four timed repetitions. "
        "Each repetition has 216 alarm changes and 192 document changes, with 54 and 48 audit-free checkpoints.",
        "@{}lrrrr@{}",
        [" & \\multicolumn{2}{c}{Alarm replay} & \\multicolumn{2}{c}{Document queries}",
         "Policy & Ordinary & Checkpoint & Ordinary & Checkpoint"],
        [
            [label] + [num(wall["timing"][subject][policy][stage])
                       for subject in SUBJECTS for stage in ("ordinary", "checkpoint")]
            for policy, label in POLICIES.items()
        ],
    )
    effects = [
        ("reclaim_focused_vs_selected_only", "Focused audit vs. primary-only"),
        ("reclaim_uniform_vs_selected_only", "Uniform audit vs. primary-only"),
        ("reclaim_focused_vs_fixed_focused", "Reclaim vs. fixed, focused"),
        ("reclaim_uniform_vs_fixed_uniform", "Reclaim vs. fixed, uniform"),
    ]
    table(
        out, "effects",
        "Paired differences in ordinary-run detections per history under shared deadlines, with "
        "95\\% block-bootstrap intervals. The first two rows compare audits that return unused time "
        "with primary-only testing. The remaining rows compare returning unused time with a fixed reserve.",
        "@{}lrr@{}", ["Contrast & Alarm replay & Document queries"],
        [[label] + [interval(wall["paired"][s][key]["ordinary"]) for s in SUBJECTS] for key, label in effects],
    )
    for subject in SUBJECTS:
        rows = []
        for policy, label in POLICIES.items():
            stats = wall["timing"][subject][policy]
            elapsed = ["/".join(num(v, 3) for v in stats[f"{key}_ms_p10_p50_p90"])
                       for key in ("ranking", "planning", "test", "stage")]
            counts = "/".join(num(stats[f], 1) for f in ("planned_primary_mean","planned_audit_mean","completed_mean"))
            rows.append([label, *elapsed, f"{stats['overrun_runs']}/{stats['runs']}", counts])
        table(
            out, f"timing-{subject}",
            f"{NAMES[subject]} timing in ordinary runs. Times show the 10th/50th/90th percentiles in ms. "
            "Test times pool attempted executions. Tests gives mean planned primary/planned audit/on-time tests.",
            "@{}lrrrrrr@{}", ["Policy & Ranking & Planning & Test & Stage & Overruns & Tests"], rows, r"\scriptsize", wide=True,
        )



def revised_checkpoint_table(out, feedback):
    rows = []
    comparisons = (
        ("reclaim_focused_vs_selected_only", "Focused audit vs. primary-only"),
        ("reclaim_uniform_vs_selected_only", "Uniform audit vs. primary-only"),
        ("reclaim_focused_vs_reclaim_uniform", "Focused vs. uniform"),
    )
    for label, key in (
        ("Timed", "checkpoint_contrasts"),
        ("Fixed cost", "modeled_checkpoint_contrasts"),
    ):
        for index, (comparison, desc) in enumerate(comparisons):
            estimates = [interval(feedback[key][s][comparison], 3) for s in SUBJECTS]
            rows.append([label if index == 0 else "", desc, *estimates])
    table(
        out, "checkpoint-effects",
        "Paired differences in distinct defects per history at audit-free checkpoints, with "
        "95\\% block-bootstrap intervals. The audited histories were acquired using a scheduler "
        "that returned unused audit time. The comparison runs themselves use the full deadline "
        "for primary testing. The fixed-cost rows use the default model setting.",
        "@{}llrr@{}", ["Experiment & Earlier feedback & Alarm replay & Document queries"], rows,
    )


def revised_feedback_table(out, feedback):
    rows = []
    for subject in SUBJECTS:
        for policy, label in (("reclaim_focused", "Focused"), ("reclaim_uniform", "Uniform")):
            entry = feedback["feedback_diagnostics"][subject][policy]
            rows.append([
                NAMES[subject], label, entry["completed_audits"], entry["failing_audits"],
                entry["audit_defects_already_found_by_primary"], entry["audit_only_defects"],
                f"{entry['changed_choice_without_audit']}/{entry['checkpoint']}",
            ])
    table(
        out, "revised-feedback",
        "Audit failures and their contribution to distinct defect detection in the revised timed experiment. "
        "Counts pool four timing repetitions. Primary counts audited defects already exposed by primary tests "
        "before the audit. Audit only counts defects that were absent from both primary and continuation results "
        "in the same run. The last column counts checkpoint ranking choices that change if earlier audit "
        "verdicts are removed while keeping the logged candidate sets and the other verdicts.",
        "@{}llrrrrr@{}",
        ["Subject & Audit & Completed & Failing & Primary & Audit only & Changed choice"],
        rows,
    )


def diagnostics_tables(out, archived, wall):
    learning, scores = [], []
    for subject in SUBJECTS:
        for policy, label in OLD.items():
            entry = archived["learners"][subject][policy]
            predictions = entry["predictions"]
            scores.append([
                NAMES[subject], label,
                *(num(predictions[k]["brier"], 3) for k in ("executed", "unobserved", "all")),
                num(predictions["all"]["development_constant_brier"], 3),
                signed(entry["paired_checkpoint_yield_spearman"]),
            ])
            if policy != "selected_only":
                learning.append([
                    NAMES[subject], label, num(entry["median_disagreement"]),
                    f"{entry.get('eligible_disagreement',0)}/{entry['ordinary']}",
                    f"{entry.get('failed_audits',0)}/{entry['completed_audits']}",
                    entry.get("unique_audit_defects", 0), f"{entry['checkpoint_switches']}/{entry['checkpoint']}",
                    entry.get("prior_audit_in_disagreement", 0), entry.get("choice_changed_without_audit", 0),
                ])
    table(
        out, "feedback",
        "Audit diagnostics from the original two timed repetitions. Disagree is the median size of the ordinary "
        "ranking disagreement. Eligible counts ordinary runs with an affordable omitted disagreement. Failures gives "
        "failing per completed audits. Unique counts audit defects absent from the same run's primary detections. "
        "Switches counts alternative rankings at checkpoints. Prior is the number of checkpoints with an earlier "
        "audited test in the disagreement. Changed counts choices that differ after removing these audit observations.",
        "@{}llrrrrrrr@{}", ["Subject & Audit & Disagree & Eligible & Failures & Unique & Switches & Prior & Changed"],
        learning, r"\scriptsize",
    )
    table(
        out, "calibration",
        "Brier scores for predictions before original ordinary runs. The constant uses failure prevalence "
        "on development tests. Spearman's correlation compares predicted test-yield differences with reference "
        "differences in distinct defect yield at checkpoints.",
        "@{}llrrrrr@{}", [r"Subject & Feedback & Executed & Unobserved & All & Constant & $\rho$"], scores,
    )
    rows = []
    for family, label in (
        ("channel_mapping", "Wrong channel mapping"), ("normalization", "Stale scaling"),
        ("persistence", "Changed persistence"),
    ):
        original = archived["monitoring"]["families"][family]
        revised = wall["monitoring_families"][family]
        rows.append([
            label, f"{original['revealed']}/{original['seeded']}", original["alarm_changing"],
            f"{revised['revealed']}/{revised['seeded']}",
            *(num(revised["ordinary_per_repeat"][p]) for p in ("selected_only", "reclaim_uniform","reclaim_focused")),
        ])
    table(
        out, "faults",
        "Seeded replay faults by family. Original and revised columns give full-suite detections out of seeded "
        "faults. Alarm counts original faults that changed alarm timestamps or counts. "
        "The revised ordinary counts are means over four timing repetitions.",
        "@{}lrrr|rrr@{}", [
            r" & \multicolumn{3}{c|}{Reference} & \multicolumn{3}{c}{Revised ordinary}",
            "Software defect & Original & Alarm & Revised & Selected-only & Uniform & Focused",
        ], rows, r"\scriptsize",
    )


def model_tables(out, model):
    lookup = {(r["parameter"], r["value"], r["subject"]): r for r in model["settings"]}
    by_subject = {s: lookup["main","default",s]["policy_means"] for s in SUBJECTS}
    table(
        out, "modeled",
        "Mean detections per generated history under the fixed costs at the default setting. Alarm and document "
        "histories contain 12 and 16 changes, respectively. The ceiling has full current verdicts and zero ranking cost.",
        "@{}lrrrr@{}", [
            r" & \multicolumn{2}{c}{Alarm replay} & \multicolumn{2}{c}{Document queries}",
            "Policy & Ordinary & Checkpoint & Ordinary & Checkpoint",
        ], [
            [label] + [num(by_subject[s][p][stage]) for s in SUBJECTS for stage in ("ordinary", "checkpoint")]
            for p, label in {**POLICIES,"retrospective_oracle":"Retrospective ceiling"}.items()
        ],
    )
    rows = []
    for param, label in (
        ("reserve","Reserve"), ("focus","Focused draw weight"), ("prior","Prior mean"),
        ("margin","Switch margin"), ("cap","Audit cap"), ("stride","Checkpoint spacing"),
        ("budget_fraction","Test-cost fraction"), ("profile_probability","Profile probability"),
    ):
        levels = sorted({val for name, val, _ in lookup if name == param})
        for val in levels:
            value = num(val * 100) + r"\%" if param in ("reserve","budget_fraction") else num(val, 3)
            cells = [
                signed(lookup[param,val,s][key])
                for s in SUBJECTS for key in ("ordinary_focused_minus_selected","checkpoint_focused_minus_uniform")
            ]
            rows.append([label if val == levels[0] else "", value, *cells])
    table(
        out, "sensitivity",
        "One-factor sensitivity of detection under fixed costs. Ordinary is focused reclamation minus selected-only "
        "feedback. Later is focused minus uniform reclamation at checkpoints. Values are mean defects per history. "
        "The profile experiment uses the fixed smaller panel. Checkpoint spacing changes the number of checkpoints.",
        "@{}llrrrr@{}", [
            r" & & \multicolumn{2}{c}{Alarm replay} & \multicolumn{2}{c}{Document queries}",
            "Parameter & Setting & Ordinary & Later & Ordinary & Later",
        ], rows, r"\scriptsize", position="H",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = read_json(OUTPUT / "review_results.json")
    archived = read_json(OUTPUT / "archive_diagnosis.json")
    feedback = read_json(OUTPUT / "rq_feedback_diagnostics.json")
    wall_tables(args.out, result["wall"])
    revised_checkpoint_table(args.out, feedback)
    revised_feedback_table(args.out, feedback)
    diagnostics_tables(args.out, archived, result["wall"])
    model_tables(args.out, result["model"])


if __name__ == "__main__":
    main()
