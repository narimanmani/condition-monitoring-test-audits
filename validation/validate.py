"""Recompute the post hoc checks for the condition-monitoring test audit study. Python 3.10+, standard library."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
D4J = "6d54320e0db5a357f9ab38a8e4d2e5aead7e1c09"
CSV_HASHES = {
    "paintcontrol": "cdf4c0c2bca580acaf7981f2608258cdf480ca821c88aa2eca6c2333c5c6b11a",
    "iofrol": "4efd94e87d4d3dca26970db5d4a5d7b0db75e5eb0c0cc1cc2807e5ad93a627b4",
}
ARCHIVE = "sensors-reviewer-reproducibility-v1.2.1.zip"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def figure_intervals(archive):
    """Check all twenty plotted triples against the saved, unrounded estimates."""
    plot = (HERE / "audit-intervals.tex").read_text("utf8")
    points = re.findall(r"\\(absolute|relative)CI\{([^}]+)\}\{([^}]+)\}\{([^}]+)\}\{([^}]+)\}", plot)
    require(len(points) == 20, "Expected two deadlines for each of ten contrasts")
    with ZipFile(archive) as src:
        contrasts = json.loads(src.read("reference/timed-rerun-tables.json"))["rerun-audit-effects"]
    for idx, (budget, y, est, lo, hi) in enumerate(points):
        subject = "monitoring" if idx < 10 else "document"
        uniform = "greedy" if subject == "monitoring" else "inherited"
        labels = ("dual_focused_vs_plain", "greedy_focused_vs_plain", "inherited_focused_vs_plain",
                  uniform + "_uniform_vs_plain", "retecs_vs_strongest")
        contrast = labels[idx // 2 % 5]
        require(budget == ("absolute" if idx % 2 == 0 else "relative"), "Deadline order")
        expected = contrasts[subject][budget][contrast]
        require(all(abs(float(val) - raw) <= 0.00500001 for val, raw in zip([est, lo, hi], expected)),
                ("Inconsistent Figure 2 point", subject, budget, contrast))


def d4j_counts(archive):
    """Only public metadata is read. No Java program or test is run."""
    records = []
    prefix = f"defects4j-{D4J}/framework/projects/"
    with ZipFile(archive) as src:
        for name in sorted(src.namelist()):
            if not (name.startswith(prefix) and name.endswith("/active-bugs.csv")):
                continue
            project = name.split("/")[-2]
            active = csv.DictReader(io.StringIO(src.read(name).decode("utf-8")))
            for bug in active:
                bid = bug["bug.id"]
                text = src.read(f"{prefix}{project}/trigger_tests/{bid}").decode("utf-8", "replace")
                triggers = {line[4:].strip() for line in text.splitlines() if line.startswith("--- ")}
                require(triggers and all("::" in t for t in triggers), (project, bid))
                records.append((project, int(bid), len(triggers)))
    require(len(records) == len({r[:2] for r in records}) == 854, "Check release and bug IDs")
    s = io.StringIO()
    writer = csv.writer(s, lineterminator="\n")
    writer.writerow(["project", "bug_id", "distinct_trigger_ids"])
    writer.writerows(sorted(records))
    return s.getvalue().encode("ascii")


def reduce_abb(data, key):
    require(hashlib.sha256(data).hexdigest() == CSV_HASHES[key], "Unexpected source bytes for " + key)
    buf = io.StringIO()
    out = csv.writer(buf, lineterminator="\n")
    cols = ["Id", "Name", "Duration", "Verdict", "Cycle"]
    out.writerow(cols)
    empty = []
    names = set()
    for row in csv.DictReader(io.StringIO(data.decode("utf8")), delimiter=";"):
        names.add(row["Name"])
        if row["LastResults"] == "[]":
            empty.append(row["Name"])
        out.writerow([int(row[v]) for v in cols])
    if key == "iofrol":
        require(len(empty) == len(names) == 1941 and set(empty) == names, "Empty histories")
    return buf.getvalue().encode("ascii")


def pack(order, cost, budget, selected=()):
    """Retain the committed tests, then skip any remaining test that does not fit."""
    out = set(selected)
    remaining = budget - sum(cost[t] for t in out)
    require(remaining >= 0, "Infeasible commitment")
    for t in order:
        if t not in out and cost[t] <= remaining:
            out.add(t)
            remaining -= cost[t]
    return out


def cycle(order, other, cost, fail):
    # Multiply all costs by 100 so 50% and 22% of that budget are exact integers.
    deadline = 50 * sum(cost.values())
    reserve = 22 * deadline // 100
    cost = {t: v * 100 for t, v in cost.items()}
    plain = pack(order, cost, deadline)
    main = pack(order, cost, deadline - reserve)
    rival = pack(other, cost, deadline - reserve)
    pool = sorted(t for t in order if t not in main and cost[t] <= reserve)
    focus = set(pool) & (rival ^ main)
    base = len(fail & plain)
    values = Counter(plain=base, with_pool=int(bool(pool)), with_focus=int(bool(focus)))
    # A smaller first packing can skip an expensive test, even if the audit
    # pool is empty. Continue that packing, without undoing its commitments.
    for t in pool or [None]:
        final = pack(order, cost, deadline, main if t is None else main | {t})
        require(sum(cost[x] for x in final) <= deadline, "Over budget")
        pu = 1 / len(pool) if pool else 1
        pf = (0.2 * pu + (0.8 / len(focus) if t in focus else 0)) if focus else pu
        for rule, prob in (("uniform", pu), ("focused", pf)):
            values[rule] += prob * len(fail & final)
            values[rule + "_audit_fail"] += prob * (t in fail)
            values[rule + "_gained"] += prob * len((final - plain) & fail)
            values[rule + "_lost"] += prob * len((plain - final) & fail)
    return values


def history(data, keep):
    by_cycle = defaultdict(dict)
    ids = set()
    for row in csv.DictReader(io.StringIO(data.decode("ascii"))):
        i, t, duration, verdict, c = map(int, row.values())
        require(i not in ids and duration > 0 and verdict in (0, 1), "Invalid record")
        ids.add(i)
        old = by_cycle[c].get(t)
        if old is None or (i < old[0] if keep == "min" else i > old[0]):
            by_cycle[c][t] = (i, duration, verdict)
    latest = {}
    totals = {"recent": Counter(), "shortest": Counter()}
    for c, tests in sorted(by_cycle.items()):
        costs = {t: x[1] for t, x in tests.items()}
        failed = {t for t, x in tests.items() if x[2]}
        recent = sorted(tests, key=lambda t: (-latest.get(t, 0), costs[t], t))
        shortest = sorted(tests, key=lambda t: (costs[t], t))
        for key, (a, b) in {"recent": (recent, shortest), "shortest": (shortest, recent)}.items():
            totals[key].update(cycle(a, b, costs, failed))
        # Full prior log is held common. No current verdict enters either ordering.
        latest.update({t: c for t in failed})
    out = dict(rows=len(ids), cycles=len(by_cycle), retained=sum(map(len, by_cycle.values())))
    for key, tot in totals.items():
        for rule in ("focused", "uniform"):
            diff = tot[rule] - tot["plain"]
            require(math.isclose(diff, tot[rule + "_gained"] - tot[rule + "_lost"], abs_tol=1e-7),
                    ("Gain-loss mismatch", key, rule))
            tot[rule + "_net"] = diff
        out[key] = {k: round(v, 6) for k, v in sorted(tot.items())}
    return out


def experiment(zip_path):
    mult = defaultdict(Counter)
    families = {"contract": "mapping", "corpus": "scaling", "policy": "persistence"}
    detected = {}
    with ZipFile(zip_path) as z:
        cases = {}
        for line in z.open("data/timed-rerun/oracles.jsonl"):
            raw = json.loads(line)
            view = raw["scenario"]["view"]
            mults = Counter(raw["items"][x] for x in raw["failed_tests"])
            mult[view["subject"]].update(mults[x] for x in raw["scenario"]["seeded"])
            cases[view["case"]] = (view["route"], raw["items"])
        with gzip.open(z.open("data/timed-rerun/decisions.jsonl.gz")) as records:
            for line in records:
                row = json.loads(line)
                if row["stage"] != "ordinary" or row["admission"] != "p95":
                    continue
                case = row["case"]
                key = (row["subject"], row["budget"], row["repeat"], case, row["policy"])
                require(key not in detected, key)
                detected[key] = {cases[case][1][x["name"]] for x in row["executed"]
                                 if x["failed"] and x["in_time"]}
        refs = json.loads(z.read("reference/timed-rerun-tables.json"))["rerun-detection"]
        timing = json.loads(z.read("data/timed-calibration/timing.json"))
    results = {"test_counts": dict(mult), "paired": {},
               "max_P95_ns": {s: max(v["p95"].values()) for s, v in timing.items()}}
    for s, n in (("monitoring", 432), ("document", 384)):
        for budget in ("absolute", "relative"):
            for primary in ("greedy", "dual_primary", "inherited"):
                focus = primary.split("_")[0] + "_focused"
                seen = 0
                counts = defaultdict(Counter)
                for (subject, b, r, case, policy), plain in detected.items():
                    if (subject, b, policy) != (s, budget, primary):
                        continue
                    seen += 1
                    new = detected[s, b, r, case, focus]
                    row = dict(both=len(new & plain), gained=len(new - plain), lost=len(plain - new))
                    counts["total"].update(row)
                    if s == "monitoring":
                        counts[families[cases[case][0]]].update(row)
                require(seen == n, (s, budget, primary))
                tot = counts["total"]
                for p, field in ((primary, "lost"), (focus, "gained")):
                    require(tot["both"] + tot[field] == 2 * refs[s][budget][p][0], p)
                results["paired"][f"{s}/{budget}/{primary}"] = dict(counts)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=HERE.parent / ARCHIVE)
    parser.add_argument("--sources", type=Path, help="Compare against the public ZIP and original CSVs")
    parser.add_argument("--out", type=Path, help="Optional new JSON report")
    args = parser.parse_args()
    figure_intervals(args.original)
    inputs = {"defects4j": (HERE / "bug-counts.csv").read_bytes()}
    for name in CSV_HASHES:
        inputs[name] = gzip.decompress((HERE / (name + ".csv.gz")).read_bytes())
    if args.sources:
        require(d4j_counts(args.sources / "defects4j.zip") == inputs["defects4j"], "Trigger counts")
        for name in CSV_HASHES:
            require(reduce_abb((args.sources / (name + ".csv")).read_bytes(), name) == inputs[name], name)
    totals = defaultdict(Counter)
    for row in csv.DictReader(io.StringIO(inputs["defects4j"].decode("ascii"))):
        number = int(row["distinct_trigger_ids"])
        for group in (row["project"], "all"):
            totals[group].update(bugs=1, single=int(number == 1), multiple=int(number > 1),
                                 over_two=int(number > 2), triggers=number)
    res = {"Defects4J": dict(totals), "timed": experiment(args.original),
           "ABB": {key: {keep: history(inputs[key], keep) for keep in ("min", "max")}
                   for key in CSV_HASHES}}
    rendered = json.dumps(res, sort_keys=True, indent=2) + "\n"
    if args.out:
        args.out.write_text(rendered, encoding="utf-8")
    require(json.loads(rendered) == json.loads((HERE / "expected.json").read_text("utf-8")),
            "Results differ from the saved report")
    print("Verified Figure 2, the paired counts, defect multiplicity and two industrial replay analyses.")
    print("Public input reconstruction also verified." if args.sources else "Used the bundled inputs.")


if __name__ == "__main__":
    main()
