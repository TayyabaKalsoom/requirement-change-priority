# Early prediction of frequently changed requirements and their priority using explainable AI

Code, processed data, result tables and prototype for the study by Tayyaba Kalsoom
(PMAS-Arid Agriculture University, Rawalpindi; NUTECH, Islamabad).

## What is here
| File | Contents |
|---|---|
| `build_dataset.py`, `convert_fineract.py`, `extract_zenodo.py`, `extract_comment_text_v2.py` | Data preparation |
| `improve_change_model.py`, `tune_phase1.py` | Phase 1: change forecast |
| `phase2_tuned.py`, `tune_phase2_cv_phase1.py` | Phase 2: priority, tuning and cross-validation |
| `compare_models.py`, `train_transformers_colab.py`, `eval_fineract.py` | Model comparison and unseen-project test |
| `table_<PROJECT>.csv.gz` | Processed requirements table, one file per project |
| `result_tables.zip` | Result tables |
| `rating_sheet_blank.xlsx` | Blank rating sheet for 150 requirements (no ratings included) |
| `prototype_app.zip`, `prototype_forest.zip`, `prototype_sample_data.zip` | Streamlit prototype, trained models, Fineract sample |
| `mongodb_download_jira.py`, `mongodb_test_new_project.py`, `mongodb_make_sample.py` | MongoDB SERVER test: download, train-on-five-projects test, sample maker |
| `mongodb_change_metrics.csv`, `mongodb_priority_metrics.csv`, `mongodb_server_forecasts.csv.gz` | MongoDB SERVER metrics and per-requirement forecasts with reasons |
| `qt_test/download_jira_cloud.py`, `qt_test/test_new_project.py` | Qt QTBUG test: download from Atlassian Cloud Jira and train-on-five-projects test |
| `qt_test/qt_change_metrics.csv`, `qt_test/qt_priority_metrics.csv`, `qt_test/qt_qtbug_forecasts.csv.gz` | Qt QTBUG metrics and per-requirement forecasts (3,969 requirements) with reasons |
| `ablation_*.py`, `ablation_*.csv` | Ablation scripts for Phase 1 and Phase 2 and their result tables |
| `rater_edit_rating_200_two_raters.csv`, `developer_check_mongodb_30.tsv` | Judgements of 200 edits by two raters (R1, R2) and one developer's check of 30 explanations; no names |

## Run the prototype
1. Extract the three `prototype_*.zip` files into the same folder. They merge into `prototype/`.
2. `cd prototype`, then `pip install -r requirements.txt`, then `streamlit run app.py`.

## Data source and licence
The processed tables are derived from public Apache Jira records:
Diamantopoulos T, Nastos DN, Symeonidis A. Apache Jira issue tracking dataset, version 3. Zenodo; 2024.
https://doi.org/10.5281/zenodo.14253918 (CC BY 4.0).
Fineract records were collected from https://issues.apache.org/jira on 11 December 2026.
MongoDB SERVER records were collected from https://jira.mongodb.org on 16 December 2026 with `mongodb_download_jira.py`. Qt QTBUG records (Suggestion and User Story issues created 2012 to April 2018) were collected from https://qt-project.atlassian.net on 18 December 2026 with `qt_test/download_jira_cloud.py`. Issue text belongs to the projects; the repository stores processed forecasts, and raw text can be downloaded again by issue key.

## Licence
Code: MIT (see `LICENSE`). Processed Apache tables: CC BY 4.0, as the source dataset.

## Changes to the shared data
Email addresses, user mentions and strings that look like passwords or keys were replaced by
placeholders. This also replaces code annotations written with `@`. Names written as ordinary words
in issue text may remain. Re-running the training scripts on these cleaned tables can therefore
differ slightly from the reported numbers.
On the cleaned Fineract sample (1,239 requirements), the prototype gave a different forecast for 2 and a
different priority level for 3, compared with the uncleaned sample.
