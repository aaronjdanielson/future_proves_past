# Replicating the SSAC 2027 paper

`replication/run_paper.sh` regenerates every number, table and figure of *Future Proves Past* and its supplementary material from the files of the release, compiles both documents, and checks every generated file against the submitted version. No step reads the data hub or the model tables: a guard (`replication/guard/sitecustomize.py`) refuses any file read outside the repository, any database connection, and any read of the model tables, so a run that finishes has used the release files only.

## Requirements

- Python 3.11 or newer with numpy, pandas, pyarrow and matplotlib. Tested with Python 3.14.6, numpy 2.4.4, pandas 3.0.2, matplotlib 3.10.8.
- `pdflatex` (tested with TeX Live 2023) to compile the paper and the supplement; without it the run stops after the generators and checks.
- `shasum` and `unzip`.

## Steps

From the repository root:

```sh
# 1. download the release asset fpp_paper_inputs_v22.zip (release paper-v22) into replication/dist/
mkdir -p replication/dist
# 2. check the download
shasum -a 256 -c replication/RELEASE_PAPER.sha256
# 3. unpack it into the repository root
unzip replication/dist/fpp_paper_inputs_v22.zip -d .
# 4. run
sh replication/run_paper.sh
```

The run checks the 80 unpacked files against their SHA-256 sums, runs the generators (each asserts the claims its text makes, so a changed number cannot pass silently), checks the numbers typed by hand in the text against the same files, compiles both documents, and compares the 78 generated files with `replication/PAPER_OUTPUTS.sha256`. Text files must match byte for byte. Figures and PDFs are byte-identical on the tested software; on other versions of matplotlib, fonts or TeX they can differ in pixels without any number changing, and the run reports them as notes. `STRICT_FIGURES=1` makes those differences errors.

## What the release contains

`fpp_paper_inputs_v22.zip` (27.6 MB; its files are listed in `replication/RELEASE_FILES_PAPER.txt`):

- the per-player scores of the fifteen 2025–26 test fits (`cache/runs/*/per_unit.csv`);
- the walk-forward and test evaluations (`conference_paper/data/walk_forward_v22`, `conference_paper/data/test_2026_v22`);
- the outputs of the analyses behind Sections 4 and 5 and the supplement: the destination scenarios, the league rules and their validation, the distilled scorecard, the context experiments, Figure 7's simulated seasons, the paired careers, the descriptive tables;
- small files exported from the data: team and club names, league ratings, the few unit columns the text uses, and the facts quoted in the introduction;
- the November 29, 2026 forecast issue and trimmed provenance files (issue dates and content hashes).

It contains no model tables and no access to the data hub. The model tables the fits were trained on are a separate release asset, described in `replication/README_TRAINING_DATA.md`.

## What needs the model tables

The files above are the outputs of steps that need the model tables built from the data hub (the tables are released separately, see `replication/README_TRAINING_DATA.md`; the data hub is not public): training the fits (`fpp`), the walk-forward evaluation, the forecast issue, the destination scenarios, the league rules, the distilled rules, the context experiments, the paired careers (`conference_paper/scripts/paired_careers_fig.py --compute`), and the exports for the light files (`conference_paper/scripts/light_inputs.py --export`, `check_hand_typed.py --export`, `figure7_2027.py --export-inputs`). The supplementary material lists every fit used (its Table 2), with the seasons each was trained and stopped on.
