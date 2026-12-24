# Data and code provenance

## Additional analyses in v1.3.0

The package retains the exact v1.2.1 archive. The added analyses use its saved records and two independent sources of evidence. `validation/bug-counts.csv` lists counts derived from active Defects4J v3.0.1 bugs. The compressed ABB Paint Control and IOF/ROL files contain five fields from the original histories. The [MIT notice](validation/ABB-LICENSE.txt) accompanies the ABB data. The [verification guide](validation/README.md) links the pinned public sources and describes how to reconstruct these inputs. The ABB analysis measures expected failing tests. It cannot identify distinct defects or measure deadline overruns.

## MetroPT-3

Narjes Davari, Bruno Veloso, Rita Ribeiro, and João Gama made MetroPT-3 available through the UCI Machine Learning Repository under Creative Commons Attribution 4.0 International. The experiment extracts time windows from the original compressor data and retains their recorded timestamps. The archived windows are available in `inputs/metropt3-windows.json`. Alarm requirements and software defects are defined by this study. [UCI dataset and citation](https://doi.org/10.24432/C5VW3R). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Archived document-query experiment

`vendor/saner/` contains the archived local runtime and Study C calibration reference used in the original experiment. See the [rights notice](vendor/saner/RIGHTS.md) and [corpus source notes](vendor/saner/study_b/source/data/SOURCES.md). The release has the exact supplied archive to verify the original study freeze. Its manuscript and study outputs are historical provenance. The prior scoring architecture and uniform-audit comparison are described in the IEEE AITest and TRACE-Select-D publications. [IEEE AITest paper](https://doi.org/10.1109/AITest70988.2026.00044). [TRACE-Select-D paper](https://doi.org/10.3390/electronics15235511).

## Frozen archives

Download these two [v1.0.0 release assets](https://github.com/narimanmani/condition-monitoring-test-audits/releases/tag/v1.0.0) into `inputs/`. The original experiment checks their exact bytes against [the freeze record](outputs/freeze.json).

| Asset | SHA-256 |
| --- | --- |
| `metropt3.zip` | `aab991a970e58210de853bb8078ce0e63abb4d9412fdc5c79792dae3d8e1721a` |
| `SANER2027_Anonymous_Reproducibility.zip` | `841724f0bb54cd8aa31ba50cca5814de3f28a9e54fa32bf07863a18cb46d9b49` |

The calibration directory in this repository contains the run-level summaries used for the 276-row comparison. The supplied archive retains the historical cell-level execution records. The [UCI download](https://archive.ics.uci.edu/static/public/791/metropt%2B3%2Bdataset.zip) is the source of the frozen MetroPT-3 ZIP.

Study code and outputs carry the authors' rights. MetroPT-3, third-party source material, and installed dependencies retain their respective terms. The authors have not assigned a repository-wide redistribution license.

## Reviewer archive for v1.1.0

The supplementary reviewer ZIP contains saved experiment evidence, the scripts that reconstruct the manuscript analyses, and the subset of the earlier software runtime needed to execute them. The document-query fixtures are generated for this study. The ZIP excludes the older full research archive, its manuscript and third-party source corpus, and the full UCI download. The retained MetroPT-3 slices are attributed above and remain under CC BY 4.0. The archived software carries the authors' rights and is supplied here for peer review. Installed dependencies remain under their own terms.

The prior v1.0.0 assets retain their original hashes and access conditions. The full reconstruction can use them to verify the original handoff, alongside v1.1.0 for the revised analysis. The reviewer ZIP reconstructs the reported figure, tables, and revised calculations from the saved decisions and retained inputs without those older ZIPs.
