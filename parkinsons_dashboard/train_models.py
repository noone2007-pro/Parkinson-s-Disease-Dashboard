"""TRAIN MODELS | leak-free modeling for the Parkinson's dashboard

Run once (about 10-20 minutes on a laptop):   python train_models.py
It writes everything the dashboard's "Modeling" tab needs into the  models/  folder.

Three jobs
    A. CLASSIFICATION  PPMI: Parkinson's Disease vs Healthy Control        (headline model)
    B. REGRESSION      PPMI: estimate the MDS-UPDRS III motor score
    C. AUDIT           Voice data: why a random split gives a fake R2 of 0.9+

Rules that keep the results honest (this is what "no mistakes" means here)
    1. The same person has many rows (visits / recordings). We ALWAYS split by person
       (PATNO / subject), so nobody is in train and test at the same time.
    2. The test set is touched once, at the very end. Model choice uses cross-validation
       on the training people only.
    3. Imputer + scaler live inside the Pipeline, so they learn from the training fold only.
    4. Columns that give the answer away are removed (see notes next to each feature list).
    5. Stacking is replaced by soft Voting: sklearn's Stacking builds its inner folds
       without respecting persons, which would leak.
"""
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import (
    GradientBoostingClassifier, GradientBoostingRegressor, HistGradientBoostingClassifier,
    HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor,
    VotingClassifier, VotingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import BayesianRidge, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
    precision_score, r2_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV, GroupKFold, GroupShuffleSplit, KFold, StratifiedGroupKFold,
    cross_val_predict, cross_validate,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from data_prep import COHORT_LABELS, VOICE_FEATURES, load_ppmi_data, load_voice_data

warnings.filterwarnings("ignore")
SEED = 42
OUT_DIR = Path(__file__).parent / "models"
OUT_DIR.mkdir(exist_ok=True)
META = {"sklearn_version": sklearn.__version__, "seed": SEED}


def log(msg):
    print(msg, flush=True)


def make_pipe(model, scale=True):
    """imputer (+ scaler) + model. Everything is fitted on the training fold only."""
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def safe_name(name):
    return name.lower().replace(" ", "_").replace("-", "_")


def cluster_bootstrap_ci(groups, metric_of_rows, n_boot=300):
    """95% interval that resamples PEOPLE (not rows), because rows of one person are not independent."""
    rng = np.random.default_rng(SEED)
    people = np.unique(groups)
    rows_of = {p: np.where(groups == p)[0] for p in people}
    values = []
    for _ in range(n_boot):
        picked = rng.choice(people, size=len(people), replace=True)
        rows = np.concatenate([rows_of[p] for p in picked])
        try:
            values.append(metric_of_rows(rows))
        except ValueError:  # a resample with a single class
            continue
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


# ============================================================
# A. CLASSIFICATION: Parkinson's Disease (1) vs Healthy Control (0)
# ============================================================
log("\n" + "=" * 70 + "\nA. CLASSIFICATION  (PD vs Healthy Control, PPMI)\n" + "=" * 70)
ppmi = load_ppmi_data()
clf_df = ppmi[ppmi["COHORT"].isin([1, 2])].reset_index(drop=True)
clf_df["target"] = (clf_df["COHORT"] == 1).astype(int)

# Used features. NOT used on purpose:
#   LEDD (PD medication: healthy people take none), hy (stage, derived from the motor exam),
#   updrs_totscore (contains Part III), subgroup / genetics (define the cohort),
#   DaTscan (a PPMI inclusion criterion, 47% missing, adds only +0.001 AUC - see ablation).
BASE_FEATURES = ["age_at_visit", "SEX", "EDUCYRS", "BMI", "moca", "upsit", "gds", "stai", "scopa", "ess", "rem"]
CLF_FEATURES = BASE_FEATURES + ["updrs1_score", "updrs2_score", "updrs3_score"]

n_before = len(clf_df)
clf_df = clf_df[clf_df[CLF_FEATURES].notna().sum(axis=1) >= 5].reset_index(drop=True)
log(f"Rows: {n_before:,} -> {len(clf_df):,} after dropping visits with fewer than 5 of {len(CLF_FEATURES)} features.")

X = clf_df[CLF_FEATURES]
y = clf_df["target"].values
groups = clf_df["PATNO"].values

# --- split by person, stratified by class ---------------------------------
splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
train_idx, test_idx = next(splitter.split(X, y, groups))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y[train_idx], y[test_idx]
g_train, g_test = groups[train_idx], groups[test_idx]
assert not set(g_train) & set(g_test), "LEAK: a person is in both train and test"
log(f"Train: {len(X_train):,} visits / {len(set(g_train)):,} people | Test: {len(X_test):,} visits / {len(set(g_test)):,} people")
log(f"PD share  train {y_train.mean():.1%}  test {y_test.mean():.1%}  -> majority-class accuracy {max(y_test.mean(), 1 - y_test.mean()):.1%}")

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
CV_SCORING = {"roc_auc": "roc_auc", "f1": "f1", "accuracy": "accuracy"}

clf_specs = {
    "Logistic Regression": (make_pipe(LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED)),
                            {"model__C": [0.1, 1.0, 10.0]}),
    "Decision Tree": (make_pipe(DecisionTreeClassifier(class_weight="balanced", random_state=SEED), scale=False),
                      {"model__max_depth": [3, 5, 8], "model__min_samples_leaf": [5, 20]}),
    "Random Forest": (make_pipe(RandomForestClassifier(class_weight="balanced_subsample", random_state=SEED, n_jobs=1), scale=False),
                      {"model__n_estimators": [200], "model__max_depth": [8, None], "model__min_samples_leaf": [3, 10]}),
    "Gradient Boosting": (make_pipe(GradientBoostingClassifier(random_state=SEED), scale=False),
                          {"model__n_estimators": [100, 200], "model__learning_rate": [0.05, 0.1], "model__max_depth": [2, 3]}),
    "Hist Gradient Boosting": (make_pipe(HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED), scale=False),
                               {"model__max_depth": [3, 5], "model__learning_rate": [0.05, 0.1], "model__max_iter": [200]}),
    "KNN": (make_pipe(KNeighborsClassifier()),
            {"model__n_neighbors": [15, 31, 51], "model__weights": ["uniform", "distance"]}),
    "Gaussian Naive Bayes": (make_pipe(GaussianNB()),
                             {"model__var_smoothing": [1e-9, 1e-8, 1e-7]}),
    "SVM Linear": (make_pipe(SVC(kernel="linear", class_weight="balanced")),
                   {"model__C": [0.1, 1.0]}),
    "SVM RBF": (make_pipe(SVC(kernel="rbf", class_weight="balanced")),
                {"model__C": [1.0, 10.0], "model__gamma": ["scale", 0.05]}),
}

clf_rows, clf_scores, clf_fitted = [], {}, {}
for name, (estimator, grid) in clf_specs.items():
    t0 = time.time()
    search = GridSearchCV(estimator, grid, cv=cv, scoring=CV_SCORING, refit="roc_auc", n_jobs=1)
    search.fit(X_train, y_train, groups=g_train)
    clf_fitted[name] = (search.best_estimator_, search.best_params_)
    i = search.best_index_
    clf_rows.append({
        "Model": name, "cv_roc_auc": search.cv_results_["mean_test_roc_auc"][i],
        "cv_roc_auc_std": search.cv_results_["std_test_roc_auc"][i],
        "cv_f1": search.cv_results_["mean_test_f1"][i], "cv_accuracy": search.cv_results_["mean_test_accuracy"][i],
        "best_params": str(search.best_params_).replace("model__", ""), "seconds": time.time() - t0,
    })
    log(f"  {name:24s} CV AUC {clf_rows[-1]['cv_roc_auc']:.4f}  ({time.time() - t0:.0f}s)  {clf_rows[-1]['best_params']}")

# --- soft Voting of the three strongest families (no inner folds, so no leak) -----
voting = VotingClassifier(
    estimators=[("lr", clone(clf_fitted["Logistic Regression"][0])),
                ("rf", clone(clf_fitted["Random Forest"][0])),
                ("hgb", clone(clf_fitted["Hist Gradient Boosting"][0]))],
    voting="soft",
)
t0 = time.time()
vote_cv = cross_validate(voting, X_train, y_train, groups=g_train, cv=cv, scoring=CV_SCORING, n_jobs=1)
voting.fit(X_train, y_train)
clf_fitted["Soft Voting"] = (voting, {"members": "LogReg + RandomForest + HistGB"})
clf_rows.append({
    "Model": "Soft Voting", "cv_roc_auc": vote_cv["test_roc_auc"].mean(), "cv_roc_auc_std": vote_cv["test_roc_auc"].std(),
    "cv_f1": vote_cv["test_f1"].mean(), "cv_accuracy": vote_cv["test_accuracy"].mean(),
    "best_params": "members: LogReg + RandomForest + HistGB", "seconds": time.time() - t0,
})
log(f"  {'Soft Voting':24s} CV AUC {clf_rows[-1]['cv_roc_auc']:.4f}")

# --- ONE evaluation on the untouched test people ---------------------------
for row in clf_rows:
    model = clf_fitted[row["Model"]][0]
    pred = model.predict(X_test)
    has_proba = hasattr(model, "predict_proba")
    score = model.predict_proba(X_test)[:, 1] if has_proba else model.decision_function(X_test)
    clf_scores[row["Model"]] = score
    tn = int(((pred == 0) & (y_test == 0)).sum())
    fp = int(((pred == 1) & (y_test == 0)).sum())
    row.update({
        "test_accuracy": accuracy_score(y_test, pred), "test_balanced_accuracy": balanced_accuracy_score(y_test, pred),
        "test_precision": precision_score(y_test, pred), "test_recall": recall_score(y_test, pred),
        "test_specificity": tn / (tn + fp), "test_f1": f1_score(y_test, pred),
        "test_roc_auc": roc_auc_score(y_test, score), "score_type": "probability" if has_proba else "decision score",
    })

clf_board = pd.DataFrame(clf_rows).sort_values("cv_roc_auc", ascending=False).reset_index(drop=True)
best_clf_name = clf_board.loc[0, "Model"]   # chosen by CROSS-VALIDATION only, never by the test set
threshold_model = clf_board[clf_board["score_type"] == "probability"].iloc[0]["Model"]
clf_board.to_csv(OUT_DIR / "clf_leaderboard.csv", index=False)
best_clf = clf_fitted[best_clf_name][0]
joblib.dump(best_clf, OUT_DIR / "clf_best_model.joblib")
log(f"\nBest classifier (by CV ROC-AUC): {best_clf_name}")
log(clf_board[["Model", "cv_roc_auc", "test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"]]
    .to_string(index=False, float_format="%.4f"))

# --- test predictions for every model (dashboard plots ROC, confusion matrix, ...) ---
test_out = clf_df.iloc[test_idx][["PATNO", "EVENT_ID", "YEAR", "sex_label", "age_at_visit"]].reset_index(drop=True)
test_out["y_true"] = y_test
for name, score in clf_scores.items():
    test_out[f"score_{safe_name(name)}"] = score
test_out["threshold_prob"] = clf_scores[threshold_model]
test_out.to_csv(OUT_DIR / "clf_test_scores.csv", index=False)

# --- uncertainty: bootstrap over people ------------------------------------
best_score = clf_scores[best_clf_name]
best_pred = best_clf.predict(X_test)
auc_ci = cluster_bootstrap_ci(g_test, lambda r: roc_auc_score(y_test[r], best_score[r]))
acc_ci = cluster_bootstrap_ci(g_test, lambda r: accuracy_score(y_test[r], best_pred[r]))
log(f"Test ROC-AUC 95% CI {auc_ci[0]:.3f}-{auc_ci[1]:.3f} | accuracy 95% CI {acc_ci[0]:.3f}-{acc_ci[1]:.3f}")

# --- permutation importance on the test people ---------------------------------
imp = permutation_importance(best_clf, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=SEED, n_jobs=1)
pd.DataFrame({"feature": CLF_FEATURES, "importance": imp.importances_mean, "std": imp.importances_std}) \
    .sort_values("importance", ascending=False).to_csv(OUT_DIR / "clf_importance.csv", index=False)

# --- ablation: how much does each feature group add? (CV on training people only) ---
ablation_sets = {
    "A  Demographics + non-motor": BASE_FEATURES,
    "B  + UPDRS I and II": BASE_FEATURES + ["updrs1_score", "updrs2_score"],
    "C  + UPDRS III (final model)": CLF_FEATURES,
    "D  + DaTscan (not used)": CLF_FEATURES + ["MIA_STRIATUM_BILAT"],
}
abl_rows = []
for label, cols in ablation_sets.items():
    res = cross_validate(clone(best_clf), clf_df.iloc[train_idx][cols], y_train, groups=g_train, cv=cv,
                         scoring={"roc_auc": "roc_auc", "accuracy": "accuracy"}, n_jobs=1)
    abl_rows.append({"feature_set": label, "n_features": len(cols),
                     "cv_roc_auc": res["test_roc_auc"].mean(), "cv_accuracy": res["test_accuracy"].mean()})
    log(f"  ablation {label:32s} AUC {abl_rows[-1]['cv_roc_auc']:.4f}  acc {abl_rows[-1]['cv_accuracy']:.4f}")
pd.DataFrame(abl_rows).to_csv(OUT_DIR / "clf_ablation.csv", index=False)

# --- does it work equally well for everyone? ------------------------------------
sub_src = test_out.assign(pred=best_pred)
sub_src["Age group"] = pd.cut(sub_src["age_at_visit"], [0, 59.99, 69.99, 120], labels=["Under 60", "60-69", "70+"]).astype(str)
sub_src["Visit"] = np.where(sub_src["YEAR"] == 0, "Baseline visit", "Follow-up visits")
sub_rows = []
for col, nice in [("sex_label", "Sex"), ("Age group", "Age group"), ("Visit", "Visit type")]:
    for value, part in sub_src.groupby(col):
        both = part["y_true"].nunique() == 2
        sub_rows.append({
            "dimension": nice, "group": value, "n_visits": len(part),
            "accuracy": accuracy_score(part["y_true"], part["pred"]),
            "recall": recall_score(part["y_true"], part["pred"]) if part["y_true"].sum() else np.nan,
            "roc_auc": roc_auc_score(part["y_true"], part[f"score_{safe_name(best_clf_name)}"]) if both else np.nan,
        })
pd.DataFrame(sub_rows).to_csv(OUT_DIR / "clf_subgroups.csv", index=False)

META["classification"] = {
    "task": "Parkinson's Disease vs Healthy Control", "features": CLF_FEATURES,
    "n_visits": int(len(clf_df)), "n_people": int(len(set(groups))),
    "n_train_visits": int(len(X_train)), "n_train_people": int(len(set(g_train))),
    "n_test_visits": int(len(X_test)), "n_test_people": int(len(set(g_test))),
    "pd_share_test": float(y_test.mean()), "baseline_accuracy": float(max(y_test.mean(), 1 - y_test.mean())),
    "best_model": best_clf_name, "threshold_model": threshold_model,
    "selection_metric": "ROC-AUC (5-fold StratifiedGroupKFold on training people)",
    "test_auc_ci": auc_ci, "test_accuracy_ci": acc_ci,
}


# ============================================================
# B. REGRESSION: estimate MDS-UPDRS III (motor exam score)
# ============================================================
log("\n" + "=" * 70 + "\nB. REGRESSION  (MDS-UPDRS III, PPMI)\n" + "=" * 70)
reg_df = ppmi.dropna(subset=["updrs3_score"]).copy()
for code, label in COHORT_LABELS.items():
    reg_df[f"cohort_{safe_name(label.replace(chr(39), ''))}"] = (reg_df["COHORT"] == code).astype(int)
COHORT_DUMMIES = [c for c in reg_df.columns if c.startswith("cohort_")]
# NOT used: hy (derived from the motor exam), updrs_totscore (contains Part III), LEDD (treatment).
REG_FEATURES = BASE_FEATURES + ["updrs1_score", "updrs2_score"] + COHORT_DUMMIES
reg_df = reg_df[reg_df[REG_FEATURES].notna().sum(axis=1) >= 5].reset_index(drop=True)

Xr = reg_df[REG_FEATURES]
yr = reg_df["updrs3_score"].values
gr = reg_df["PATNO"].values
r_train, r_test = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(Xr, yr, gr))
Xr_train, Xr_test, yr_train, yr_test = Xr.iloc[r_train], Xr.iloc[r_test], yr[r_train], yr[r_test]
gr_train, gr_test = gr[r_train], gr[r_test]
assert not set(gr_train) & set(gr_test), "LEAK: a person is in both train and test"
log(f"Train: {len(Xr_train):,} visits / {len(set(gr_train)):,} people | Test: {len(Xr_test):,} visits / {len(set(gr_test)):,} people")

reg_cv = GroupKFold(n_splits=5)
REG_SCORING = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}

reg_specs = {
    "Linear Regression": (make_pipe(LinearRegression()), {"model__fit_intercept": [True, False]}),
    "Ridge": (make_pipe(Ridge()), {"model__alpha": [0.1, 1.0, 10.0, 100.0]}),
    "Bayesian Ridge": (make_pipe(BayesianRidge()), {"model__alpha_1": [1e-6, 1e-4], "model__lambda_1": [1e-6, 1e-4]}),
    "Decision Tree": (make_pipe(DecisionTreeRegressor(random_state=SEED), scale=False),
                      {"model__max_depth": [4, 6, 10], "model__min_samples_leaf": [5, 20]}),
    "Random Forest": (make_pipe(RandomForestRegressor(random_state=SEED, n_jobs=1), scale=False),
                      {"model__n_estimators": [200], "model__max_depth": [8, None], "model__min_samples_leaf": [3, 10]}),
    "Gradient Boosting": (make_pipe(GradientBoostingRegressor(random_state=SEED), scale=False),
                          {"model__n_estimators": [100, 200], "model__learning_rate": [0.05, 0.1], "model__max_depth": [2, 3]}),
    "Hist Gradient Boosting": (make_pipe(HistGradientBoostingRegressor(random_state=SEED), scale=False),
                               {"model__max_depth": [3, 5], "model__learning_rate": [0.05, 0.1], "model__max_iter": [200]}),
    "KNN": (make_pipe(KNeighborsRegressor()), {"model__n_neighbors": [15, 31], "model__weights": ["uniform", "distance"]}),
    "SVR Linear": (make_pipe(SVR(kernel="linear")), {"model__C": [1.0, 10.0]}),
    "SVR RBF": (make_pipe(SVR(kernel="rbf")), {"model__C": [10.0, 100.0]}),
}

reg_rows, reg_preds, reg_fitted = [], {}, {}
for name, (estimator, grid) in reg_specs.items():
    t0 = time.time()
    search = GridSearchCV(estimator, grid, cv=reg_cv, scoring=REG_SCORING, refit="rmse", n_jobs=1)
    search.fit(Xr_train, yr_train, groups=gr_train)
    reg_fitted[name] = (search.best_estimator_, search.best_params_)
    i = search.best_index_
    reg_rows.append({
        "Model": name, "cv_rmse": -search.cv_results_["mean_test_rmse"][i],
        "cv_mae": -search.cv_results_["mean_test_mae"][i], "cv_r2": search.cv_results_["mean_test_r2"][i],
        "best_params": str(search.best_params_).replace("model__", ""), "seconds": time.time() - t0,
    })
    log(f"  {name:24s} CV RMSE {reg_rows[-1]['cv_rmse']:.3f}  ({time.time() - t0:.0f}s)  {reg_rows[-1]['best_params']}")

reg_voting = VotingRegressor(estimators=[
    ("ridge", clone(reg_fitted["Ridge"][0])), ("rf", clone(reg_fitted["Random Forest"][0])),
    ("hgb", clone(reg_fitted["Hist Gradient Boosting"][0]))])
t0 = time.time()
rv_cv = cross_validate(reg_voting, Xr_train, yr_train, groups=gr_train, cv=reg_cv, scoring=REG_SCORING, n_jobs=1)
reg_voting.fit(Xr_train, yr_train)
reg_fitted["Voting"] = (reg_voting, {"members": "Ridge + RandomForest + HistGB"})
reg_rows.append({"Model": "Voting", "cv_rmse": -rv_cv["test_rmse"].mean(), "cv_mae": -rv_cv["test_mae"].mean(),
                 "cv_r2": rv_cv["test_r2"].mean(), "best_params": "members: Ridge + RandomForest + HistGB",
                 "seconds": time.time() - t0})
log(f"  {'Voting':24s} CV RMSE {reg_rows[-1]['cv_rmse']:.3f}")

for row in reg_rows:
    pred = reg_fitted[row["Model"]][0].predict(Xr_test)
    reg_preds[row["Model"]] = pred
    row.update({"test_mae": mean_absolute_error(yr_test, pred),
                "test_rmse": mean_squared_error(yr_test, pred) ** 0.5, "test_r2": r2_score(yr_test, pred)})

reg_board = pd.DataFrame(reg_rows).sort_values("cv_rmse", ascending=True).reset_index(drop=True)
best_reg_name = reg_board.loc[0, "Model"]   # chosen by cross-validation only
reg_board.to_csv(OUT_DIR / "reg_leaderboard.csv", index=False)
best_reg = reg_fitted[best_reg_name][0]
joblib.dump(best_reg, OUT_DIR / "reg_best_model.joblib")
log(f"\nBest regressor (by CV RMSE): {best_reg_name}")
log(reg_board[["Model", "cv_rmse", "test_mae", "test_rmse", "test_r2"]].to_string(index=False, float_format="%.3f"))

reg_out = reg_df.iloc[r_test][["PATNO", "EVENT_ID", "YEAR", "cohort"]].reset_index(drop=True)
reg_out["y_true"] = yr_test
for name, pred in reg_preds.items():
    reg_out[f"pred_{safe_name(name)}"] = pred
reg_out.to_csv(OUT_DIR / "reg_test_predictions.csv", index=False)

best_reg_pred = reg_preds[best_reg_name]
r2_ci = cluster_bootstrap_ci(gr_test, lambda r: r2_score(yr_test[r], best_reg_pred[r]))
mae_ci = cluster_bootstrap_ci(gr_test, lambda r: mean_absolute_error(yr_test[r], best_reg_pred[r]))
imp_r = permutation_importance(best_reg, Xr_test, yr_test, scoring="neg_root_mean_squared_error",
                               n_repeats=10, random_state=SEED, n_jobs=1)
pd.DataFrame({"feature": REG_FEATURES, "importance": imp_r.importances_mean, "std": imp_r.importances_std}) \
    .sort_values("importance", ascending=False).to_csv(OUT_DIR / "reg_importance.csv", index=False)

META["regression"] = {
    "task": "MDS-UPDRS III motor score", "features": REG_FEATURES,
    "n_visits": int(len(reg_df)), "n_people": int(len(set(gr))),
    "n_train_people": int(len(set(gr_train))), "n_test_people": int(len(set(gr_test))), "n_test_visits": int(len(Xr_test)),
    "baseline_rmse": float(mean_squared_error(yr_test, np.full_like(yr_test, yr_train.mean(), dtype=float)) ** 0.5),
    "baseline_mae": float(mean_absolute_error(yr_test, np.full_like(yr_test, yr_train.mean(), dtype=float))),
    "best_model": best_reg_name, "selection_metric": "RMSE (5-fold GroupKFold on training people)",
    "test_r2_ci": r2_ci, "test_mae_ci": mae_ci,
}


# ============================================================
# C. AUDIT: voice data, patient-wise split vs random split
# ============================================================
log("\n" + "=" * 70 + "\nC. VOICE AUDIT  (why random splits lie)\n" + "=" * 70)
voice = load_voice_data()
v_y = voice["total_UPDRS"]
v_groups = voice["subject"]
voice_sets = {
    "Voice features only": VOICE_FEATURES,
    "Voice + age + sex + time": VOICE_FEATURES + ["age", "sex", "test_time"],
}
voice_models = {
    "Ridge": make_pipe(Ridge(alpha=10.0)),
    "Hist Gradient Boosting": HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, random_state=SEED),
    "Random Forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=3, random_state=SEED, n_jobs=1),
}
audit_rows = []
for set_name, cols in voice_sets.items():
    for model_name, model in voice_models.items():
        for scheme, splitter_ in [("Split by patient (honest)", GroupKFold(n_splits=5)),
                                  ("Random split (leaks)", KFold(n_splits=5, shuffle=True, random_state=SEED))]:
            pred = cross_val_predict(model, voice[cols], v_y, cv=splitter_, groups=v_groups)
            audit_rows.append({"feature_set": set_name, "model": model_name, "scheme": scheme,
                               "r2": r2_score(v_y, pred), "rmse": mean_squared_error(v_y, pred) ** 0.5})
        log(f"  {set_name:26s} {model_name:24s} honest R2 {audit_rows[-2]['r2']:.3f} | random R2 {audit_rows[-1]['r2']:.3f}")
pd.DataFrame(audit_rows).to_csv(OUT_DIR / "voice_audit.csv", index=False)
META["voice_audit"] = {"n_patients": int(v_groups.nunique()), "n_recordings": int(len(voice)),
                       "baseline_rmse": float(v_y.std(ddof=0))}

with open(OUT_DIR / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(META, f, indent=2)
log("\nDone. Files written to: " + str(OUT_DIR))
