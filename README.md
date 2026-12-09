# Learning to Generate Diverse Molecules

Reproduction repository for the 10-703 report by Prachi Goyal and Jacob Rast. It contains the experiment code, frozen protocols, checkpoints, and archived outputs used to study RDKit property coverage and KRAS G12D search, including the Petra continuation and the Astra comparisons.

## Submitted deliverables

- [Final report](deliverables/Learning_to_Generate_Diverse_Molecules.pdf)
- [Poster](deliverables/MOLECULAR_DIVERSITY_ICML_LATEX-5.pdf)
- [Presentation slides](deliverables/MOLECULAR_DIVERSITY_REPORT.pdf)
- [Poster video](deliverables/rast_goyal_10703_poster_video.mov)

## Reproduce the reported results

From the repository root, use Python 3.11 or later.

```sh
python3 scripts/reproduce_report.py > reproduced-results.json
shasum -a 256 -c experiments/evidence/adapter-sha256.txt
```

The script recomputes RDKit coverage and repeat counts from the archived episodes and checks the plotted coverage curves. It verifies the KRAS ranked score curves, reads the saved Qwen docking and search-level tallies, and recomputes the Astra search-level hit rates from the nomination manifests and Boltz-2 receipts. It recovers the 26-update Instruct and Thinking comparison from the saved evaluation records. The Astra High and Ultra numbers come from the original follow-up, including its recovered Boltz-2 batches.

To rescore the original RDKit responses against the frozen task definitions and verify every reported episode against the archived table, install the project and use `--rescore-rdkit`.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
python scripts/reproduce_report.py --rescore-rdkit > rescored-results.json
python -m pytest
molrl --config configs/baseline_fixture.yaml
```

The fixture command runs a small synthetic evaluation and writes to `results/fixture_baseline/`. TeX Live with pdfLaTeX and BibTeX can rebuild the report from the included LaTeX and plot data.

```sh
latexmk -cd -pdf -interaction=nonstopmode -halt-on-error report/main.tex
```

## Experiment map

| Report result | Code and protocol | Archived evidence |
| --- | --- | --- |
| RDKit coverage, per-task results, and coverage by attempt | [Local runner](scripts/run_rdkit.py), [frozen trainers](experiments/frozen/), [protocols](experiments/protocols/), [tasks](configs/) | [Episodes](report/data/rdkit-episode-coverage.csv), [raw responses](experiments/evidence/rdkit-responses.jsonl), [adapter checksums](experiments/evidence/adapter-sha256.txt) |
| KRAS pretrained and three docking PPO policies | [Docking controls](experiments/gx10/run_kras_docking_controls.sh), [matched search](experiments/gx10/run_kras_matched_1024.sh), [Uni-Dock runner](run_kras_docking_followup.py) | [Ranked scores and search counts](report/data/kras-ranked-scores.json) |
| Petra continuation and evaluation | [Boltz-2 continuation](experiments/gx10/run_kras_cascade.sh), [gated verifier](experiments/gx10/gated_ppo.py), [matched search](experiments/gx10/run_kras_matched_1024.sh) | [Update 4 scores and provenance](report/data/kras-ranked-scores.json) under `matched/update-4` |
| Astra Low, High, and Ultra | [Hosted benchmark runners](results/kras_qwen_astra_head_to_head_prepared/) | [Astra Low](experiments/evidence/astra-low/), [Astra High and Ultra](experiments/evidence/astra-high-ultra/) |
| Instruct and Thinking at 26 updates, plus run timings | [Instruct](experiments/gx10/run_stage1_cuda13.sh), [Thinking](experiments/gx10/run_stage2_cuda13.sh) | [Instruct summary](experiments/evidence/gx10-instruct-summary.json), [Thinking update 26](experiments/evidence/gx10-thinking-update26-eval.txt), [Thinking full-run summary](experiments/evidence/gx10-thinking-summary.json) |

[Live rerun instructions](experiments/README.md) cover the CUDA setup, pinned model snapshots, and archived GX10 dependencies. Running the offline checks and building the report requires no GPU or hosted model access.
