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

## Run the prototype
1. Extract the three `prototype_*.zip` files into the same folder. They merge into `prototype/`.
2. `cd prototype`, then `pip install -r requirements.txt`, then `streamlit run app.py`.

## Data source and licence
The processed tables are derived from public Apache Jira records:
Diamantopoulos T, Nastos DN, Symeonidis A. Apache Jira issue tracking dataset, version 3. Zenodo; 2024.
https://doi.org/10.5281/zenodo.14253918 (CC BY 4.0).
Fineract records were collected from https://issues.apache.org/jira on 11 December 2026.

## Changes to the shared data
Email addresses, user mentions and strings that look like passwords or keys were replaced by
placeholders. This also replaces code annotations written with `@`. Names written as ordinary words
in issue text may remain. Re-running the training scripts on these cleaned tables can therefore
differ slightly from the reported numbers.
On the cleaned Fineract sample (1,239 requirements), the prototype gave a different forecast for 2 and a
different priority level for 3, compared with the uncleaned sample.
