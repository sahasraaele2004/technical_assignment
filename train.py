"""Binary equipment-failure prediction on the AI4I 2020 dataset."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
OUT = HERE / "outputs"

def load():
    df = pd.read_csv(HERE / "data" / "ai4i2020.csv", encoding="utf-8-sig")
    X = pd.DataFrame({
        "quality": df["Type"].map({"L": 0, "M": 1, "H": 2}),
        "air_temp": df["Air temperature [K]"],
        "process_temp": df["Process temperature [K]"],
        "rpm": df["Rotational speed [rpm]"],
        "torque": df["Torque [Nm]"],
        "tool_wear": df["Tool wear [min]"],
    })
    # Engineered features
    X["temp_diff"] = X.process_temp - X.air_temp           # heat dissipation
    X["power_w"] = X.torque * X.rpm * 2 * np.pi / 60       # mechanical power
    X["strain"] = X.tool_wear * X.torque                   # overstrain
    # TWF/HDF/PWF/OSF/RNF are failure-mode flags: using them would leak the target.
    return X, df["Machine failure"]

def main():
    OUT.mkdir(exist_ok=True)
    X, y = load()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    models = {
        "Logistic Regression": (
            Pipeline([("scale", StandardScaler()),
                      ("clf", LogisticRegression(class_weight="balanced", max_iter=5000))]),
            {"clf__C": [0.01, 0.1, 1, 10]}),
        "Random Forest": (
            Pipeline([("clf", RandomForestClassifier(class_weight="balanced", random_state=42))]),
            {"clf__n_estimators": [300], "clf__max_depth": [6, 10, None],
             "clf__min_samples_leaf": [1, 3, 10]}),
    }
    rows, report = [], [f"Rows: {len(X)}  Failure rate: {y.mean():.2%}\n"]
    for name, (pipe, grid) in models.items():
        s = GridSearchCV(pipe, grid, cv=cv, scoring="average_precision", n_jobs=-1,
                         return_train_score=True).fit(Xtr, ytr)
        m, i = s.best_estimator_, s.best_index_
        pred, prob = m.predict(Xte), m.predict_proba(Xte)[:, 1]
        rows.append({
            "model": name,
            "precision": precision_score(yte, pred), "recall": recall_score(yte, pred),
            "f1": f1_score(yte, pred), "roc_auc": roc_auc_score(yte, prob),
            "pr_auc": average_precision_score(yte, prob),
            "train_f1": f1_score(ytr, m.predict(Xtr)),
            "cv_train_pr_auc": s.cv_results_["mean_train_score"][i],
            "cv_val_pr_auc": s.best_score_,
        })
        imp = permutation_importance(m, Xte, yte, scoring="average_precision",
                                     n_repeats=10, random_state=42)
        top = pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False)
        report += [f"== {name} ==", f"Best params: {s.best_params_}",
                   f"Confusion matrix [[TN FP] [FN TP]]: {confusion_matrix(yte, pred).tolist()}",
                   classification_report(yte, pred, digits=3),
                   "Permutation importance (drop in PR-AUC):", top.round(3).to_string(), ""]
    table = pd.DataFrame(rows).set_index("model").round(3)
    table.to_csv(OUT / "metrics.csv")
    report.append(table.T.to_string())
    (OUT / "report.txt").write_text("\n".join(report))
    print("\n".join(report))

if __name__ == "__main__":
    main()
