# Reproducibility package v1.3.0

**Auditing Skipped Regression Tests in Condition-Monitoring Software**

This [versioned release](https://github.com/narimanmani/condition-monitoring-test-audits/releases/tag/v1.3.0) combines the unchanged v1.2.1 archive with the analyses added during revision. The nested archive includes 34,680 decisions from the independently calibrated timed study. The new checks reuse those measurements and examine public Defects4J and ABB records. No additional timing runs were performed.

## Verify the additions offline

Extract the outer ZIP first. In the extracted folder, leave the nested ZIP in place and run the following command with Python 3.10 or later. The new checks use only the Python standard library.

```text
python -B validation/validate.py --out checked-additions.json
```

The script reads the original timing records directly from the nested ZIP. It compares every estimate and endpoint in the Figure 2 source with the unrounded Table 4 values to half a unit in the last printed decimal. It recomputes defect multiplicities, paired gains and losses, and expected failure counts on the industrial histories. It compares the results with `validation/expected.json`. No project builds or Java tests run during this procedure.

| Manuscript location | Evidence in the JSON report |
| --- | --- |
| Section 3.4 | `timed.max_P95_ns` gives the largest individual P95 estimate in each catalog. The 22% reserves use the absolute deadlines in the original calibration. |
| Section 5.3 | `timed.paired` gives the document counts by time budget and primary ranking. Each key includes both timing repetitions. |
| Section 5.4 | `timed.paired` gives the alarm counts by budget, ranking and family. Each gain or loss is a change-specific defect found by just one complete schedule in the same repetition. |
| Section 5.5 and Appendix C | `timed.test_counts` counts revealing tests per distinct seeded defect. `Defects4J` contains the number of triggers per project and overall. |
| Table A13 | `ABB` gives each dataset, duplicate handling rule and primary ranking. The printed differences are `uniform_net` and `focused_net`. The report also provides the plain totals and the expected gains, losses, and failures of the audits themselves. |

## Verify the original numerical results

Extract `sensors-reviewer-reproducibility-v1.2.1.zip` to its own directory. Open that directory and follow its README. The following commands reproduce the original 18 numerical tables and Figure 1 from saved records using the original dependencies. The original environment used 64-bit CPython 3.13.13. Install the dependencies only if they are missing.

```text
python -m pip install -r requirements.txt
python -B verify.py --out reproduced-values.json
```

The original numerical tables are Tables 2–7 and A1–A12. Some captions, headers and typography differ in the revised manuscript. The values are unchanged. The new checks are separate so that the original archive and its checksums remain intact.

## Reconstruct the public inputs independently

The following downloads are optional. The default checks use the derived records supplied in `validation/`.

1. Save the [Defects4J v3.0.1 source snapshot](https://codeload.github.com/rjust/defects4j/zip/6d54320e0db5a357f9ab38a8e4d2e5aead7e1c09) as `public/defects4j.zip`. For each active project–bug pair the script counts unique identifiers on trigger lines beginning with three hyphens. It excludes deprecated IDs. Only the resulting counts appear in `bug-counts.csv`. The scripts use no archived Java sources or stack traces as execution inputs.
2. Save [Paint Control](https://api.bitbucket.org/2.0/repositories/HelgeS/atcs-data/src/85bae8b6dd58ef7d49c4c15690ba628a5187d4f7/paintcontrol.csv) and [IOF/ROL](https://api.bitbucket.org/2.0/repositories/HelgeS/atcs-data/src/85bae8b6dd58ef7d49c4c15690ba628a5187d4f7/iofrol.csv) from Helge Spieker's [Adaptive Test Case Selection dataset](https://bitbucket.org/HelgeS/atcs-data/src/85bae8b6dd58ef7d49c4c15690ba628a5187d4f7/) as `public/paintcontrol.csv` and `public/iofrol.csv`. Preserve the source bytes. The script checks each digest and compares the five selected fields with the bundled compressed CSVs. Their original MIT notice is in `validation/ABB-LICENSE.txt`.
3. From the outer extracted directory, run the command below.

```text
python -B validation/validate.py --sources public
```

## Interpretation

The Defects4J records describe known bugs with at least one trigger. They cannot measure how often a suite misses every manifestation of a bug. Tests in this benchmark may have been added or changed after a report. The counts show how often multiple trigger identifiers occur in that benchmark.

The ABB replay uses the raw 25,594 Paint Control rows and 32,260 IOF/ROL rows. The IOF/ROL summary lists 30,319 verdicts. The raw file has 30,319 rows with nonempty prior results and 1,941 with empty prior results, one for each test name. We include both groups and reconstruct history from earlier cycles only. The optional public-input check verifies the empty history count. Keeping the smallest execution ID per test name and cycle leaves 22,260 and 27,664 records. Repeating the analysis with the largest ID assesses sensitivity to repeated executions. We make no assumption that identifier order represents time within a cycle.

The duration field supplies an assumed fixed cost. A verdict of 1 denotes failure. Only earlier cycles supply failure history. A shared past isolates the immediate scheduling comparison. The simulator uses a budget of half the current cycle's summed durations and omits ranking overhead. It enumerates the possible single-audit draws and returns unused time to the primary order. When no omitted test is affordable, it resumes the committed order. The totals are expectations over draws on these particular logs. They do not estimate unique defects, measured stage overruns, or learning from selectively acquired verdicts.

The SHA-256 manifest at the archive root covers all other files in the outer archive.
