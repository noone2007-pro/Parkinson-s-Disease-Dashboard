# Parkinson's Disease Dashboard (Dash + Plotly + scikit-learn)

One app, four tabs. Same structure as the reference dashboards:
`imports -> data -> model -> styling -> layout -> callbacks -> run`.

## Run in VS Code

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:8050**. Keep the three CSV files in `data/`.

The `models/` folder already contains the trained results. To retrain from scratch (10-20 min, once):

```bash
python train_models.py
```

## Tabs

| Tab | Source | What it answers |
|---|---|---|
| 01 Voice telemonitoring | `parkinsons_cleaned1.csv` | Which voice features track UPDRS severity? |
| 02 PPMI clinical visits | `parkinsons_ppmi_cleaned2.csv` | How do cohorts differ and progress? |
| 03 Cohort & enrollment | `parkinsons_cleaned__3_.csv` | Who enrolled, when, through which pathway? |
| 04 Modeling | `train_models.py` -> `models/` | Leak-free models, an audit of the voice data, and a **Predict** form |

## Modeling results (all measured on people the models never saw)

| Task | Selected model (by cross-validation) | Result on unseen people |
|---|---|---|
| Parkinson's vs Healthy (PPMI) | Gradient Boosting | ROC-AUC 0.994 (95% CI 0.989-0.997), accuracy 97.4% (96.1-98.4%), precision 97.7%, recall 99.0%, F1 98.4%. Always answering "Parkinson's" scores 79.3%. |
| MDS-UPDRS III motor score (PPMI) | Voting (Ridge + RF + HistGB) | MAE 5.65 points (5.26-6.04), R2 0.69 (0.67-0.73). Guessing the mean gives MAE 12.03. |
| Voice -> UPDRS | none (audit only) | Split by patient: R2 below 0 for every model. Random split: R2 up to 0.97 (fake, patient leakage). |

**Why ROC-AUC for the classifier?** 79% of visits are Parkinson's, so accuracy alone is inflated; ROC-AUC ignores the imbalance. Precision, recall and F1 are reported too, and the dashboard has a threshold slider.

## The Predict form (Modeling tab -> "Predict: try a visit")

Type the values of one clinic visit (or load a typical Healthy / Parkinson's example) and press **Predict**:

- the saved classifier returns the **probability of Parkinson's**;
- the saved regressor returns the **estimated UPDRS III** (it never uses the UPDRS III box as input; if you fill it, the app only compares).
- Empty boxes are allowed: the pipeline fills them with the training median. At least 5 values are required.
- It is a study tool, not a diagnosis.

The form loads `models/clf_best_model.joblib` and `models/reg_best_model.joblib`. If your scikit-learn version differs and loading fails, run `python train_models.py` once and restart.

## What keeps the modeling honest

1. **Split by person** (`PATNO` / `subject`): nobody is in train and test together (asserted in code).
2. **Model chosen by cross-validation on training people only**; the test set is used once.
3. **Imputer and scaler inside the Pipeline**, fitted per training fold.
4. **Answer-giving columns removed:** LEDD (medication), Hoehn & Yahr stage, total UPDRS (contains Part III), cohort subgroup / genetics, DaTscan (inclusion criterion; adds only +0.001 AUC).
5. **Soft Voting instead of Stacking:** sklearn's Stacking builds inner folds that ignore people, which would leak.
6. **Uncertainty:** 95% intervals come from resampling people, not rows.
7. **Ablation and subgroup checks** are shown in the app (without any motor exam the classifier still reaches AUC 0.85; accuracy is 96-99% across sex, age and visit type).

## Limits you should state in the report

- The classifier separates PD patients from healthy volunteers using clinical exams; UPDRS III is how PD is recognised, so a very high score is expected. It is a study model, not a diagnostic tool.
- The regression's R2 of 0.69 is driven partly by separating cohorts; inside the Parkinson's group alone R2 is about 0.29 (MAE 9.2 points).
- The enrollment dataset (tab 3) was not modeled: it holds administrative flags, and any target would be circular.
- Assumptions: PPMI `SEX` 0 = Female, 1 = Male; voice `sex` 0 = Male, 1 = Female.

## Files

```
parkinsons_dashboard/
  app.py             # dashboard (4 tabs)
  data_prep.py       # loading + cleaning, shared by app.py and train_models.py
  train_models.py    # trains and evaluates everything, writes models/
  requirements.txt
  README.md
  data/              # the three CSV files
  models/            # leaderboards, test predictions, importances, metadata, saved models
```
