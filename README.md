# Auditing Skipped Regression Tests in Condition-Monitoring Software

Reproducibility artifact for the *Sensors* manuscript by Nariman Mani, Xiaozhou Li, Shakthi Yasas Weerasinghe, Amr S. Abdelfattah, and Tomas Cerny.

The study measures which seeded software defects deadline-limited regression tests detect when the scheduler audits some skipped tests. It compares immediate detections with detections at later checkpoints that use only primary tests. The alarm workflow replays recorded MetroPT-3 compressor readings. The document-query subject uses generated requirement changes and a reused local backend.

## Reproduce the results

[Download the v1.3.0 package](https://github.com/narimanmani/condition-monitoring-test-audits/releases/download/v1.3.0/condition-monitoring-test-audits-v1.3.0.zip) and check its [SHA-256 checksum](https://github.com/narimanmani/condition-monitoring-test-audits/releases/download/v1.3.0/condition-monitoring-test-audits-v1.3.0.zip.sha256). Choose the named package under Assets. GitHub's automatic source archives omit the nested v1.2.1 ZIP.

Extract the package and leave the nested ZIP in place. Run the following command in the extracted directory with Python 3.10 or later. It uses only the standard library.

~~~text
python -B validation/validate.py --out checked-additions.json
~~~

This checks the intervals in Figure 2, paired detections, defect multiplicity, Defects4J trigger counts and two industrial replays. The [verification guide](validation/README.md) maps checks to the paper and explains how to compare the bundled inputs with the original public records.

To verify the original 18 numerical tables and the illustrated alarm onset in Figure 1, extract `sensors-reviewer-reproducibility-v1.2.1.zip` into a separate directory and run these commands there. The reference environment is Windows 11 with Python 3.13.13.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B verify.py --out reproduced-values.json
~~~

To rebuild the package from the v1.3.0 source tree, download the [v1.2.1 ZIP](https://github.com/narimanmani/condition-monitoring-test-audits/releases/download/v1.2.1/sensors-reviewer-reproducibility-v1.2.1.zip) into the repository root and run `python -B scripts/build_package.py sensors-reviewer-reproducibility-v1.2.1.zip --dest runs`. The builder verifies the original archive's digest before including it.

## Independently calibrated timed study

The evaluation covers two repeats of 408 generated changes and captures the scheduled phases, completed verdicts, stop signals, and stage return times. [Timed protocol](timed_revision/PROTOCOL.md) · [Development measurements](timed_revision/outputs/calibration-2026-12-13/) · [Evaluation records](timed_revision/outputs/timed-2026-12-13/)

The numerical report gives the paired effects and timing trade-offs. The command below recomputes it from the saved data. [Verified numerical report](timed_revision/outputs/timed-results-2026-12-13.json)

~~~powershell
python -B timed_revision/verify_timed.py timed_revision/outputs/timed-2026-12-13 timed_revision/outputs/calibration-2026-12-13 --expected timed_revision/outputs/timed-results-2026-12-13.json
~~~

### Retiming on a new machine

Install the repository dependencies and obtain the original inputs as described below. These commands write new outputs under `runs/` and measure times on the local machine.

~~~powershell
python -B timed_revision/run_experiment.py calibrate --output runs/full-length-calibration
python -B timed_revision/run_experiment.py evaluate --calibration runs/full-length-calibration --output runs/full-length-timed
python -B timed_revision/verify_timed.py runs/full-length-timed runs/full-length-calibration --output runs/full-length-results.json
~~~

## Reconstruction of the earlier study

The reference environment is Windows 11 with Python 3.13.13. The following commands use the GitHub CLI. Run the following in PowerShell.

```powershell
gh repo clone narimanmani/condition-monitoring-test-audits -- --branch v1.1.0
Set-Location condition-monitoring-test-audits
gh release download v1.0.0 --repo narimanmani/condition-monitoring-test-audits --dir inputs --pattern metropt3.zip --pattern SANER2027_Anonymous_Reproducibility.zip
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B scripts/reproduce.py
```

The full runner also rebuilds the MetroPT-3 windows from the frozen download and checks the original archive and 276-row calibration handoff. It matches nine reports and the 13 LaTeX tables. The runner writes the tables, reports, and alarm replay figure to `reproduced/`. Use `--out PATH` to choose a new output directory. Both modes work in temporary copies of the inputs.

## Replay-length calibration check

Run `python -B scripts/check_replay_calibration.py` from the repository root. To run the check from the v1.1.0 reviewer ZIP, copy the companion `check_replay_calibration.py` release asset into the extracted `scripts/` directory first. The check reads the archived timed decisions, counts the alarm detections separately by repeat, and repeats the fixed-cost alarm comparison with comparison-test costs taken from the same-length April event tests. It holds the original deadline and the ranking and planning costs fixed. Use `--out PATH` to save the JSON results.

The checks cover 3,990 saved decisions from the original timed experiment, 24,480 saved decisions from the expanded timed experiment, and 7,680 history-by-setting records from the fixed-cost study. These counts include repeated decisions and settings. The study compares results at the history or version-pair level, as specified in the respective protocols. The alarm walkthrough shows how a seeded software defect changes alarm outputs. Its timings and counts describe software conformance on the replay inputs.

## Find the evidence

| Manuscript evidence | Saved evidence | Analysis |
| --- | --- | --- |
| Independently calibrated timed detection, stage return, and checkpoint feedback | [Development calibration](timed_revision/outputs/calibration-2026-12-13/) and [recorded executions](timed_revision/outputs/timed-2026-12-13/) | [Timed results](timed_revision/outputs/timed-results-2026-12-13.json) and [verifier](timed_revision/verify_timed.py) |
| Earlier ordinary runs, checkpoints, and measured timing | [Saved decisions, commitments, and oracle verdicts](review_revision/outputs/wall/) | [Paired estimates](review_revision/outputs/review_results.json), [timing CSV](review_revision/outputs/wall_timing.csv), and [checkpoint contrasts](review_revision/outputs/rq_feedback_diagnostics.json) |
| Phase and overall cutoffs, alarm-onset endpoint, and gaps | [Revised executions and oracle verdicts](review_revision/outputs/wall/) and [retained windows](inputs/metropt3-windows.json) | [Deadline and gap sensitivity](review_revision/outputs/deadline_sensitivity.json) and [reconstruction](review_revision/analyze_deadlines.py) |
| Audit failure yield, unique detections, and changes in ranking | [Original executions](outputs/evaluation/) and [revised executions](review_revision/outputs/wall/) | [Original audit and calibration diagnostics](review_revision/outputs/archive_diagnosis.json) and [expanded audit diagnostics](review_revision/outputs/rq_feedback_diagnostics.json) |
| Fixed-cost default and sensitivity analyses | [Modeled decisions and per-history results](review_revision/outputs/model/) | [Fixed-cost results](review_revision/outputs/review_results.json) |
| Alarm replay, fault families, and persistence-boundary checks | [Replay windows](inputs/metropt3-windows.json) and [saved oracle verdicts](outputs/evaluation/oracles.jsonl) | [Case study](outputs/report/CASE_STUDY.md), [fault table](paper/tables/faults.tex), and [alarm replay figure](paper/figures/alarm-replay.pdf) |
| Reused document-query calibration | [Saved calibration summaries](outputs/saner_calibration/) and [archived Study C comparison data](vendor/saner/study_c/expected_execution/) | [276-row calibration check](outputs/saner_calibration_check.json) |

[Original protocol](PROTOCOL.md), [original configuration](experiment.json), [revision protocol](review_revision/PROTOCOL.md), and [revision configuration](review_revision/design.json) describe the comparisons, inputs, and measures. [Original freeze](outputs/freeze.json), [revision freeze](review_revision/outputs/wall/freeze.json), and [completion manifests](review_revision/outputs/) preserve checksums for inputs and recorded evidence. [Paper tables](paper/tables/) and the [figure script](scripts/make_alarm_figure.py) let readers trace the manuscript outputs to the analytical inputs.

## Run the experiments again

The commands below create new run directories using the frozen study design and development-time estimates. Run them from the repository root with the dependencies installed. Wall-clock verdict availability can change with the machine and operating-system scheduling. Use the archived reconstruction above to check the values printed in the manuscript.

```powershell
.\.venv\Scripts\python.exe -B src/run.py evaluate --output runs/original
.\.venv\Scripts\python.exe -B src/analyze.py --run runs/original --out runs/original-report
.\.venv\Scripts\python.exe -B review_revision/run_revision.py --output runs/wall
.\.venv\Scripts\python.exe -B review_revision/run_model.py --wall runs/wall --output runs/model
```

See [data and code provenance](PROVENANCE.md) for the release archives, input checksums, authorship, and reuse terms.
