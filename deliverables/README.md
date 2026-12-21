# Deliverables

What was handed in for CSD361. Everything here is produced from the code and results in the rest of the repository.

| Path | What it is |
|---|---|
| [`report/Final_Report_CSD361.pdf`](report/Final_Report_CSD361.pdf) | The final report (IEEE conference format, 8 pages) |
| `report/Final_Report_CSD361.docx` | Editable Word version of the same report |
| `report/paper.tex`, `report/figures/` | LaTeX source and every figure in the report |
| `report/make_figures.py` | Rebuilds all figures and `report/numbers.json` from the result files (no training) |
| `report/numbers.json` | Every number printed in the paper, read from the result files |
| `presentation/Wildfire_Segmentation_Under_Smoke_with_contributions.pptx` | The final slide deck |
| [`presentation/PRESENTER_GUIDE.md`](presentation/PRESENTER_GUIDE.md) | Speaker notes, slide by slide |
| `presentation/GAMMA_PASTE.md` | Slide text in plain Markdown |
| `presentation/images/` | The figures used in the slides |
| [`SUBMISSION.md`](SUBMISSION.md) | Which command and result file produced each table and figure |

Rebuild the report figures from `xoftr/` (needs the trained runs and the aligned cache, since some figures re-run the models):

```bash
python ../deliverables/report/make_figures.py
```

The script reads results from `output_root` in `xoftr/local_config.json`, or `<repository>/workspace/results` if that file is missing.
