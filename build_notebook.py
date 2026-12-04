"""Builds spam_classification.ipynb from the cell list below (keeps the notebook diff-friendly)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# CMP6202 – Spam e-mail classification with classical machine learning
**Dataset:** UCI Spambase (Hopkins *et al.*, 1999), 4,601 e-mails × 57 numeric features, licence **CC BY 4.0**.
**Task:** binary classification – predict `is_spam` (1 = spam, 0 = legitimate "ham").

Notebook structure (mirrors the report sections):
1. Setup and data loading
2. Data quality checks (nulls, types, duplicates, label conflicts)
3. Train/test split (de-duplicate **before** splitting, stratified 80/20)
4. Exploratory data analysis – training set only
5. Pre-processing pipelines
6. Baseline models with 5-fold stratified cross-validation
7. Hyperparameter tuning (GridSearchCV)
8. Evaluation on "seen" (training) data
9. Final evaluation on the held-out test set
10. Further improvements: decision-threshold tuning, leakage experiment, feature importance, learning curve

> **Generative AI note:** the structure of this notebook and parts of the code were drafted with the help of Claude (Anthropic).
> Every cell was run, the outputs were checked against independent calculations (e.g. class counts by hand with `value_counts`,
> metrics cross-checked against the confusion matrix), and the author can explain each step. See section 1.3 of the report.
""")

md("## 1. Setup and data loading")
code(r"""
# Standard library
import os, time, warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# Third-party
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import (train_test_split, StratifiedKFold, cross_validate,
                                     GridSearchCV, cross_val_predict, learning_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, confusion_matrix, ConfusionMatrixDisplay,
                             RocCurveDisplay, PrecisionRecallDisplay, precision_recall_curve)
from sklearn.inspection import permutation_importance
import sklearn

RANDOM_STATE = 42                     # one seed used everywhere -> fully reproducible results
FIG_DIR, RES_DIR, PROC_DIR = "figures", "results", "data/processed"
for d in (FIG_DIR, RES_DIR, PROC_DIR):
    os.makedirs(d, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight"})

def savefig(name):
    # Save the current matplotlib figure into figures/ so the report uses exactly these images
    plt.savefig(os.path.join(FIG_DIR, name))

print("scikit-learn", sklearn.__version__, "| pandas", pd.__version__, "| numpy", np.__version__)
""")

code(r"""
# The raw file has no header row. Column names come from spambase.names (UCI documentation):
# 48 word_freq_* (% of words in the e-mail that match WORD), 6 char_freq_* (% of characters),
# 3 capital_run_length_* (statistics of runs of consecutive capital letters), then the class label.
with open("data/spambase.names") as fh:
    feature_names = [ln.split(":")[0].strip() for ln in fh
                     if ln.strip() and ":" in ln and not ln.startswith("|")][:57]
assert len(feature_names) == 57

df_raw = pd.read_csv("data/spambase.data", header=None, names=feature_names + ["is_spam"])
print("Shape:", df_raw.shape)
df_raw.head()
""")

md("## 2. Data quality checks")
code(r"""
# 2.1 Types and missing values
print("dtypes:", df_raw.dtypes.value_counts().to_dict())
print("Missing values in total:", int(df_raw.isna().sum().sum()))
print("Any negative values:", bool((df_raw[feature_names] < 0).any().any()))

# Percentage features should lie in [0, 100]
pct_cols = [c for c in feature_names if c.startswith(("word_freq", "char_freq"))]
print("Percentage features outside [0,100]:", int(((df_raw[pct_cols] < 0) | (df_raw[pct_cols] > 100)).sum().sum()))

# 2.2 Class balance (raw)
print("\nClass counts (raw):\n", df_raw["is_spam"].value_counts().rename({0: "ham", 1: "spam"}))
""")

code(r"""
# 2.3 Duplicate rows. Identical feature vectors in both train and test would leak information
# and inflate test scores, so we check for them before splitting.
n_dup = int(df_raw.duplicated().sum())
n_dup_feat = int(df_raw[feature_names].duplicated().sum())
# Conflicting duplicates = same features but different labels (label noise)
conflicts = int((df_raw.groupby(feature_names)["is_spam"].nunique() > 1).sum())
print(f"Exact duplicate rows: {n_dup} ({n_dup/len(df_raw):.1%})")
print(f"Duplicate feature vectors: {n_dup_feat}; with conflicting labels: {conflicts}")
print("Duplicates by class:\n", df_raw[df_raw.duplicated()]["is_spam"].value_counts().rename({0: "ham", 1: "spam"}))

df = df_raw.drop_duplicates().reset_index(drop=True)
print("\nAfter de-duplication:", df.shape, "| spam share = %.3f" % df["is_spam"].mean())
df.to_csv(os.path.join(PROC_DIR, "spambase_dedup.csv"), index=False)
""")

md("## 3. Train/test split\nStratified 80/20 split on the de-duplicated data. The test set is put aside and only touched once, in section 9.")
code(r"""
X = df[feature_names]
y = df["is_spam"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)

print("Train:", X_train.shape, "spam share %.3f" % y_train.mean())
print("Test: ", X_test.shape, "spam share %.3f" % y_test.mean())

# Persist the split so it can be inspected / reused
X_train.assign(is_spam=y_train).to_csv(os.path.join(PROC_DIR, "train.csv"), index=False)
X_test.assign(is_spam=y_test).to_csv(os.path.join(PROC_DIR, "test.csv"), index=False)
""")

md("## 4. Exploratory data analysis (training set only)")
code(r"""
train = X_train.assign(is_spam=y_train)

# 4.1 Class balance
fig, ax = plt.subplots(figsize=(4.5, 3.2))
counts = train["is_spam"].map({0: "Ham (0)", 1: "Spam (1)"}).value_counts()
ax.bar(counts.index, counts.values, color=["#4C72B0", "#DD8452"])
for i, v in enumerate(counts.values):
    ax.text(i, v + 20, f"{v} ({v/len(train):.1%})", ha="center")
ax.set_title("Fig. 1 – Class distribution (training set)")
ax.set_ylabel("Number of e-mails"); ax.set_ylim(0, counts.max() * 1.15)
savefig("fig1_class_balance.png"); plt.show()
""")

code(r"""
# 4.2 Summary statistics: sparsity and skewness
summary = pd.DataFrame({
    "mean": X_train.mean(), "median": X_train.median(), "max": X_train.max(),
    "pct_zero": (X_train == 0).mean() * 100, "skew": X_train.skew()})
summary.round(2).to_csv(os.path.join(RES_DIR, "feature_summary_train.csv"))
print("Median %% of zeros across the 54 word/char features: %.1f%%" % summary.loc[pct_cols, "pct_zero"].median())
print("Features with |skew| > 5: %d of 57" % (summary["skew"].abs() > 5).sum())
summary.sort_values("skew", ascending=False).head(8).round(2)
""")

code(r"""
# 4.3 Distribution of a few features before and after log1p transform
show = ["char_freq_!", "word_freq_remove", "capital_run_length_total"]
fig, axes = plt.subplots(2, 3, figsize=(11, 5.5))
for j, c in enumerate(show):
    sns.histplot(data=train, x=c, hue="is_spam", bins=40, ax=axes[0, j], element="step", stat="density", common_norm=False)
    axes[0, j].set_title(f"{c} (raw)")
    sns.histplot(x=np.log1p(train[c]), hue=train["is_spam"], bins=40, ax=axes[1, j], element="step", stat="density", common_norm=False)
    axes[1, j].set_title(f"log1p({c})"); axes[1, j].set_xlabel(f"log1p({c})")
fig.suptitle("Fig. 2 – Heavy right skew and zero-inflation; log1p compresses the tail", y=1.02)
plt.tight_layout(); savefig("fig2_distributions.png"); plt.show()
""")

code(r"""
# 4.4 Which features separate the classes most? Compare class means (log1p scale for comparability)
logtrain = np.log1p(X_train)
diff = (logtrain[y_train == 1].mean() - logtrain[y_train == 0].mean()).sort_values()
top = pd.concat([diff.head(8), diff.tail(8)])
fig, ax = plt.subplots(figsize=(7, 5.5))
ax.barh(top.index, top.values, color=["#4C72B0" if v < 0 else "#DD8452" for v in top.values])
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("Mean log1p(value): spam − ham")
ax.set_title("Fig. 3 – Features most associated with spam (orange) and ham (blue)")
savefig("fig3_class_mean_diff.png"); plt.show()
""")

code(r"""
# 4.5 Box plots of capital-letter run lengths by class (log scale) – also shows outliers
caps = ["capital_run_length_average", "capital_run_length_longest", "capital_run_length_total"]
long = train.melt(id_vars="is_spam", value_vars=caps, var_name="feature", value_name="value")
long["class"] = long["is_spam"].map({0: "Ham", 1: "Spam"})
fig, ax = plt.subplots(figsize=(9, 3.8))
sns.boxplot(data=long, x="feature", y="value", hue="class", ax=ax, palette=["#4C72B0", "#DD8452"], fliersize=2)
ax.set_yscale("log"); ax.set_xlabel(""); ax.set_ylabel("value (log scale)")
ax.set_title("Fig. 4 – Capital-letter run lengths by class")
savefig("fig4_capitals_boxplot.png"); plt.show()

# Outlier count using the 1.5*IQR rule on the raw scale
q1, q3 = X_train[caps].quantile(0.25), X_train[caps].quantile(0.75)
print("Rows beyond Q3+1.5*IQR:", ((X_train[caps] > q3 + 1.5 * (q3 - q1))).sum().to_dict())
""")

code(r"""
# 4.6 Correlation structure (Spearman – robust to skew). Show the most correlated pairs + heatmap.
corr = X_train.corr(method="spearman")
pairs = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
         .rename("rho").reset_index().sort_values("rho", key=abs, ascending=False))
pairs.head(15).to_csv(os.path.join(RES_DIR, "top_correlated_pairs.csv"), index=False)
print(pairs.head(10).round(3).to_string(index=False))

sel = list(dict.fromkeys(pairs.head(12)[["level_0", "level_1"]].values.ravel()))
fig, ax = plt.subplots(figsize=(8, 6.5))
sns.heatmap(corr.loc[sel, sel], cmap="vlag", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f", ax=ax, annot_kws={"size": 7})
ax.set_title("Fig. 5 – Spearman correlation of the most inter-correlated features")
savefig("fig5_correlation.png"); plt.show()
""")

code(r"""
# 4.7 Point-biserial style check: Spearman correlation of each feature with the label (top 10)
target_corr = X_train.apply(lambda s: s.corr(y_train, method="spearman")).sort_values(key=abs, ascending=False)
target_corr.round(3).to_csv(os.path.join(RES_DIR, "feature_target_spearman.csv"))
target_corr.head(10).round(3)
""")

md("## 5. Pre-processing pipelines\nAll transformations are inside `Pipeline` objects so they are fitted on training folds only (no leakage during cross-validation).")
code(r"""
log1p = FunctionTransformer(np.log1p, feature_names_out="one-to-one")   # compress heavy right tails

def make_pipelines():
    # Fresh, unfitted pipelines for each experiment
    return {
        "Dummy (majority)": Pipeline([("clf", DummyClassifier(strategy="most_frequent"))]),
        "Logistic Regression": Pipeline([("log", log1p), ("scale", StandardScaler()),
                                          ("clf", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE))]),
        "SVM (RBF)": Pipeline([("log", log1p), ("scale", StandardScaler()),
                               ("clf", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE))]),
        # Tree ensembles are invariant to monotonic transforms, so no scaling/log needed
        "Random Forest": Pipeline([("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))]),
        "Hist Gradient Boosting": Pipeline([("clf", HistGradientBoostingClassifier(random_state=RANDOM_STATE))]),
    }
""")

md("## 6. Baseline models – 5-fold stratified cross-validation on the training set")
code(r"""
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
from sklearn.metrics import make_scorer
SCORING = {"accuracy": "accuracy", "precision": make_scorer(precision_score, zero_division=0), "recall": "recall",
           "f1": "f1", "roc_auc": "roc_auc", "pr_auc": "average_precision"}

def cv_table(models):
    rows = []
    for name, pipe in models.items():
        t0 = time.time()
        r = cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=-1, error_score=0)
        row = {"model": name}
        for m in SCORING:
            row[m] = r[f"test_{m}"].mean(); row[m + "_sd"] = r[f"test_{m}"].std()
        row["fit_time_s"] = r["fit_time"].mean(); row["wall_s"] = time.time() - t0
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")

baseline_cv = cv_table(make_pipelines())
baseline_cv.round(4).to_csv(os.path.join(RES_DIR, "cv_baseline.csv"))
baseline_cv[["accuracy", "precision", "recall", "f1", "f1_sd", "roc_auc", "pr_auc", "fit_time_s"]].round(4)
""")

code(r"""
# Ablation: does the log1p transform actually help the linear model? (justifies a pre-processing choice)
abl = {
    "LR – scaled only": Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE))]),
    "LR – log1p + scaled": Pipeline([("log", log1p), ("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE))]),
    "SVM – scaled only": Pipeline([("scale", StandardScaler()), ("clf", SVC(random_state=RANDOM_STATE))]),
    "SVM – log1p + scaled": Pipeline([("log", log1p), ("scale", StandardScaler()), ("clf", SVC(random_state=RANDOM_STATE))]),
}
ablation_cv = cv_table(abl)
ablation_cv.round(4).to_csv(os.path.join(RES_DIR, "cv_log_ablation.csv"))
ablation_cv[["accuracy", "precision", "recall", "f1", "roc_auc"]].round(4)
""")

md("## 7. Hyperparameter tuning (GridSearchCV, 5-fold stratified, optimising F1)")
code(r"""
grids = {
    "Logistic Regression": {"clf__C": [0.01, 0.1, 1, 10, 100], "clf__penalty": ["l2"],
                             "clf__class_weight": [None, "balanced"]},
    "SVM (RBF)": {"clf__C": [0.3, 1, 3, 10, 30], "clf__gamma": ["scale", 0.003, 0.01, 0.03]},
    "Random Forest": {"clf__n_estimators": [300, 600], "clf__max_features": ["sqrt", 0.2],
                      "clf__min_samples_leaf": [1, 2], "clf__max_depth": [None, 25]},
    "Hist Gradient Boosting": {"clf__learning_rate": [0.03, 0.1], "clf__max_iter": [200, 500],
                               "clf__max_leaf_nodes": [15, 31], "clf__l2_regularization": [0.0, 1.0]},
}
base = make_pipelines()
tuned, tuning_rows = {}, []
for name, grid in grids.items():
    t0 = time.time()
    gs = GridSearchCV(base[name], grid, cv=cv, scoring=SCORING, refit="f1", n_jobs=-1)
    gs.fit(X_train, y_train)
    tuned[name] = gs.best_estimator_
    i = gs.best_index_
    tuning_rows.append({"model": name, "n_candidates": len(gs.cv_results_["params"]),
                        "best_params": {k.replace("clf__", ""): v for k, v in gs.best_params_.items()},
                        **{m: gs.cv_results_[f"mean_test_{m}"][i] for m in SCORING},
                        "f1_sd": gs.cv_results_["std_test_f1"][i], "search_s": time.time() - t0})
    print(f"{name}: best F1={gs.best_score_:.4f} in {time.time()-t0:.0f}s -> {gs.best_params_}")

tuned_cv = pd.DataFrame(tuning_rows).set_index("model")
tuned_cv.to_csv(os.path.join(RES_DIR, "cv_tuned.csv"))
tuned_cv.drop(columns="best_params").round(4)
""")

code(r"""
# Compare default vs tuned CV F1 (Fig. 6)
cmp = pd.DataFrame({"Default": baseline_cv.loc[tuned_cv.index, "f1"], "Tuned": tuned_cv["f1"]})
err = pd.DataFrame({"Default": baseline_cv.loc[tuned_cv.index, "f1_sd"], "Tuned": tuned_cv["f1_sd"]})
ax = cmp.plot.bar(yerr=err, capsize=3, figsize=(8, 3.8), rot=0, color=["#AAB7C4", "#2E6F9E"])
ax.set_ylim(0.85, 0.97); ax.set_ylabel("Mean 5-fold CV F1 (± SD)")
ax.set_title("Fig. 6 – Cross-validated F1 before and after grid search"); ax.set_xlabel("")
for c in ax.containers:
    if hasattr(c, "datavalues"):
        ax.bar_label(c, fmt="%.3f", fontsize=8, padding=2)
savefig("fig6_default_vs_tuned.png"); plt.show()
""")

md("## 8. Evaluation on \"seen\" data (training set) vs cross-validation")
code(r"""
def metrics(y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {"accuracy": accuracy_score(y_true, y_pred), "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred), "f1": f1_score(y_true, y_pred),
            "roc_auc": roc_auc_score(y_true, y_prob), "pr_auc": average_precision_score(y_true, y_prob),
            "fpr": fp / (fp + tn), "FP": fp, "FN": fn}

seen_rows = []
for name, model in tuned.items():          # best_estimator_ is already refitted on the full training set
    m = metrics(y_train, model.predict(X_train), model.predict_proba(X_train)[:, 1])
    seen_rows.append({"model": name, **m, "cv_f1": tuned_cv.loc[name, "f1"],
                      "gap_f1 (train-cv)": m["f1"] - tuned_cv.loc[name, "f1"]})
seen = pd.DataFrame(seen_rows).set_index("model")
seen.round(4).to_csv(os.path.join(RES_DIR, "seen_train_metrics.csv"))
seen[["accuracy", "precision", "recall", "f1", "cv_f1", "gap_f1 (train-cv)", "FP", "FN"]].round(4)
""")

code(r"""
# Learning curve for the two strongest model families – diagnoses over/under-fitting (Fig. 7)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, name in zip(axes, ["Logistic Regression", "Hist Gradient Boosting"]):
    sizes, tr, va = learning_curve(tuned[name], X_train, y_train, cv=cv, scoring="f1",
                                   train_sizes=np.linspace(0.1, 1.0, 6), n_jobs=-1)
    for s, lab in [(tr, "Training F1"), (va, "CV F1")]:
        ax.plot(sizes, s.mean(1), marker="o", label=lab)
        ax.fill_between(sizes, s.mean(1) - s.std(1), s.mean(1) + s.std(1), alpha=0.15)
    ax.set_title(name); ax.set_xlabel("Training examples"); ax.legend()
axes[0].set_ylabel("F1")
fig.suptitle("Fig. 7 – Learning curves (5-fold CV)", y=1.03)
plt.tight_layout(); savefig("fig7_learning_curves.png"); plt.show()
""")

md("## 9. Final evaluation on the held-out test set (unseen data)")
code(r"""
test_rows, probs = [], {}
dummy = make_pipelines()["Dummy (majority)"].fit(X_train, y_train)
for name, model in {"Dummy (majority)": dummy, **tuned}.items():
    p = model.predict_proba(X_test)[:, 1]; probs[name] = p
    test_rows.append({"model": name, **metrics(y_test, model.predict(X_test), p)})
test_res = pd.DataFrame(test_rows).set_index("model")
test_res.round(4).to_csv(os.path.join(RES_DIR, "test_metrics.csv"))
test_res.round(4)
""")

code(r"""
# Fig. 8 – comparative bar chart of test metrics
plot_df = test_res.drop(index="Dummy (majority)")[["accuracy", "precision", "recall", "f1", "roc_auc"]]
ax = plot_df.T.plot.bar(figsize=(10, 4), rot=0, width=0.8)
ax.set_ylim(0.85, 1.0); ax.set_ylabel("Score on test set")
ax.set_title("Fig. 8 – Test-set comparison of tuned models (n = %d)" % len(y_test))
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8, frameon=False)
savefig("fig8_test_comparison.png"); plt.show()

# Fig. 9 – ROC and precision-recall curves
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for name, model in tuned.items():
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=axes[0], name=name)
    PrecisionRecallDisplay.from_estimator(model, X_test, y_test, ax=axes[1], name=name)
axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
axes[0].set_title("ROC curves (test)"); axes[1].set_title("Precision–recall curves (test)")
fig.suptitle("Fig. 9 – Threshold-independent comparison", y=1.02)
plt.tight_layout(); savefig("fig9_roc_pr.png"); plt.show()
""")

code(r"""
# Fig. 10 – confusion matrices for the best linear and best ensemble model at the default 0.5 threshold
best_name = test_res.drop(index="Dummy (majority)")["f1"].idxmax()
print("Best test F1:", best_name)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, name in zip(axes, ["Logistic Regression", best_name]):
    ConfusionMatrixDisplay.from_estimator(tuned[name], X_test, y_test, display_labels=["Ham", "Spam"],
                                          cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(name)
fig.suptitle("Fig. 10 – Confusion matrices on the test set (threshold 0.5)", y=1.02)
plt.tight_layout(); savefig("fig10_confusion.png"); plt.show()
""")

md("## 10. Further improvements\n### 10.1 Decision-threshold tuning for a low false-positive rate\nQuarantining a legitimate e-mail is costlier than letting one spam through. We choose the threshold on **out-of-fold training predictions** (not the test set) for several precision targets (0.97–0.99), then apply each once to the test set.")
code(r"""
thr_rows = []
oof = cross_val_predict(tuned[best_name], X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
prec, rec, thr = precision_recall_curve(y_train, oof)
thr_rows.append({"target_precision": "default (0.5)", "threshold": 0.5,
                 "oof_precision": precision_score(y_train, oof >= 0.5), "oof_recall": recall_score(y_train, oof >= 0.5),
                 **metrics(y_test, (probs[best_name] >= 0.5).astype(int), probs[best_name])})
for target in [0.97, 0.98, 0.99]:
    ok = np.where(prec[:-1] >= target)[0]
    t_star = thr[ok[0]]                         # lowest threshold whose OOF precision reaches the target
    pred = (probs[best_name] >= t_star).astype(int)
    thr_rows.append({"target_precision": target, "threshold": t_star, "oof_precision": prec[ok[0]],
                     "oof_recall": rec[ok[0]], **metrics(y_test, pred, probs[best_name])})
thr_res = pd.DataFrame(thr_rows).set_index("target_precision")
thr_res.round(4).to_csv(os.path.join(RES_DIR, "threshold_tuning.csv"))
thr_res[["threshold", "oof_precision", "oof_recall", "accuracy", "precision", "recall", "f1", "fpr", "FP", "FN"]].round(4)
""")

code(r"""
# Fig. 11 – confusion matrix of the best model at the tuned threshold
t_best = thr_res.loc[0.97, "threshold"]   # chosen operating point (see report §5)
fig, ax = plt.subplots(figsize=(4.3, 3.8))
ConfusionMatrixDisplay.from_predictions(y_test, (probs[best_name] >= t_best).astype(int),
                                        display_labels=["Ham", "Spam"], cmap="Greens", ax=ax, colorbar=False)
ax.set_title(f"Fig. 11 – {best_name}\nthreshold = {t_best:.2f}")
savefig("fig11_confusion_tuned_threshold.png"); plt.show()
""")

md("### 10.2 Leakage experiment – what if duplicates had **not** been removed?")
code(r"""
# Repeat the identical split/model on the raw data (with 391 duplicates) over 10 random seeds
# and compare with the de-duplicated version. Uses the tuned best model's hyperparameters.
from sklearn.base import clone
rows = []
for seed in range(10):
    for label, data in [("raw (with duplicates)", df_raw), ("de-duplicated", df)]:
        Xa, Xb, ya, yb = train_test_split(data[feature_names], data["is_spam"], test_size=0.2,
                                          stratify=data["is_spam"], random_state=seed)
        mdl = clone(tuned[best_name]).fit(Xa, ya)
        # how many test rows have an identical copy in the training set?
        overlap = Xb.merge(Xa.drop_duplicates(), how="inner", on=feature_names).shape[0]
        rows.append({"data": label, "seed": seed, "test_acc": accuracy_score(yb, mdl.predict(Xb)),
                     "test_f1": f1_score(yb, mdl.predict(Xb)), "test_rows_seen_in_train": overlap})
leak = pd.DataFrame(rows)
leak_summary = leak.groupby("data")[["test_acc", "test_f1", "test_rows_seen_in_train"]].agg(["mean", "std"]).round(4)
leak_summary.to_csv(os.path.join(RES_DIR, "leakage_experiment.csv"))
leak_summary
""")

md("### 10.3 Feature importance (interpretation)")
code(r"""
# Permutation importance on the TEST set: drop in F1 when a feature is shuffled (model-agnostic)
pi = permutation_importance(tuned[best_name], X_test, y_test, scoring="f1", n_repeats=20,
                            random_state=RANDOM_STATE, n_jobs=-1)
imp = pd.DataFrame({"mean": pi.importances_mean, "sd": pi.importances_std}, index=feature_names).sort_values("mean", ascending=False)
imp.round(4).to_csv(os.path.join(RES_DIR, "permutation_importance.csv"))

# Logistic regression coefficients (standardised log1p features -> comparable magnitudes)
lr = tuned["Logistic Regression"].named_steps["clf"]
coef = pd.Series(lr.coef_[0], index=feature_names).sort_values()
coef.round(4).to_csv(os.path.join(RES_DIR, "lr_coefficients.csv"))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
top15 = imp.head(15)[::-1]
axes[0].barh(top15.index, top15["mean"], xerr=top15["sd"], color="#2E6F9E")
axes[0].set_title(f"Permutation importance – {best_name}"); axes[0].set_xlabel("Mean drop in test F1")
c = pd.concat([coef.head(8), coef.tail(8)])
axes[1].barh(c.index, c.values, color=["#4C72B0" if v < 0 else "#DD8452" for v in c.values])
axes[1].axvline(0, color="k", lw=0.8)
axes[1].set_title("Logistic Regression coefficients"); axes[1].set_xlabel("Coefficient (→ spam)")
fig.suptitle("Fig. 12 – What drives the predictions?", y=1.01)
plt.tight_layout(); savefig("fig12_importance.png"); plt.show()
imp.head(10).round(4)
""")

md("### 10.4 Feature-selection experiment – dropping the dataset-specific 'HP' features\nWords such as *george*, *hp*, *hpl*, *650* identify the original collector's mailbox. A deployable filter should not rely on them, so we measure the cost of removing them.")
code(r"""
site_specific = ["word_freq_george", "word_freq_hp", "word_freq_hpl", "word_freq_650", "word_freq_857",
                 "word_freq_415", "word_freq_labs", "word_freq_lab", "word_freq_telnet", "word_freq_1999"]
keep = [c for c in feature_names if c not in site_specific]
rows = []
for name in ["Logistic Regression", best_name]:
    for label, cols in [("all 57 features", feature_names), (f"{len(keep)} generic features", keep)]:
        mdl = clone(tuned[name]).fit(X_train[cols], y_train)
        p = mdl.predict_proba(X_test[cols])[:, 1]
        rows.append({"model": name, "features": label, **metrics(y_test, (p >= 0.5).astype(int), p)})
fs = pd.DataFrame(rows).set_index(["model", "features"])
fs.round(4).to_csv(os.path.join(RES_DIR, "feature_selection_site_specific.csv"))
fs[["accuracy", "precision", "recall", "f1", "roc_auc", "FP", "FN"]].round(4)
""")

code(r"""
# Save final model hyperparameters and environment info for reproducibility
with open(os.path.join(RES_DIR, "final_model.txt"), "w") as fh:
    fh.write(f"Best model: {best_name}\n{tuned[best_name]}\nTuned threshold: {t_best:.4f}\n")
    fh.write(f"sklearn {sklearn.__version__}, pandas {pd.__version__}, numpy {np.__version__}\n")
print(open(os.path.join(RES_DIR, "final_model.txt")).read())
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "spam_classification.ipynb")
print("notebook written with", len(cells), "cells")
