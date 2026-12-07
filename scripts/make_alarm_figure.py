"""Build the manuscript alarm replay figure from the frozen study report."""

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
DEFAULT_REPORT = HERE.parent / "outputs" / "report" / "report.json"
BLUE = "#166079"
DARK = "#172638"
GRAY = "#536376"
GRID = "#ced7de"
AMBER = "#974021"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": DARK,
        "axes.labelcolor": DARK,
        "xtick.color": DARK,
        "ytick.color": DARK,
        "pdf.fonttype": 42,
    }
)


def alarm_replay(report, output: Path):
    case = report["case_example"]["row"]
    healthy = case["healthy_observed"]
    changed = case["changed_observed"]
    first_sample = datetime.fromisoformat(changed["first_sample"])
    healthy_times = [datetime.fromisoformat(value) for value in healthy["alarms"]]
    changed_times = [datetime.fromisoformat(value) for value in changed["alarms"]]
    last_onset = max(healthy_times + changed_times)

    fig, ax = plt.subplots(figsize=(6.25, 1.75))
    fig.subplots_adjust(left=0.286, right=0.963, bottom=0.29, top=0.91)
    ax.set(
        xlim=(first_sample - timedelta(minutes=4), last_onset + timedelta(minutes=6)),
        ylim=(-0.40, 1.42),
        yticks=[1, 0],
        yticklabels=[
            f"Healthy: {healthy['rule']['field']} ({len(healthy_times)})",
            f"Changed: {changed['rule']['field']} ({len(changed_times)})",
        ],
        xlabel="Recorded time on 23 May 2020",
    )
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.65)
    for times, position, color in ((healthy_times, 1, BLUE), (changed_times, 0, AMBER)):
        ax.axhline(position, color=GRID, linewidth=0.75)
        ax.vlines(times, position - 0.17, position + 0.17, colors=color, linewidth=2.1)
    ax.xaxis.set_major_locator(mdates.MinuteLocator(byminute=[15, 45]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.tick_params(axis="y", length=0, pad=7, labelsize=8.3)
    for side in ("left", "top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    fig.savefig(output, facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    alarm_replay(report, args.out)


if __name__ == "__main__":
    main()
