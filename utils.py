"""Shared data + modeling helpers for the Claim Settlement Bias dashboard."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix,
)

TARGET_COL = "POLICY_STATUS"
POSITIVE_LABEL = "Approved Death Claim"   # 1 = approved, 0 = repudiated


def _to_number(s: pd.Series) -> pd.Series:
    """Strip thousands separators / stray text and coerce to numeric."""
    return pd.to_numeric(
        s.astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )


def load_data(file) -> pd.DataFrame:
    """Read the raw insurance CSV and clean the key columns."""
    df = pd.read_csv(file)
    df.columns = [c.strip() for c in df.columns]
    for col in ["SUM_ASSURED", "PI_ANNUAL_INCOME"]:
        if col in df.columns:
            df[col] = _to_number(df[col])
    if "PI_AGE" in df.columns:
        df["PI_AGE"] = _to_number(df["PI_AGE"])
    # binary target: 1 = approved, 0 = repudiated
    df["target"] = (df[TARGET_COL] == POSITIVE_LABEL).astype(int)
    for col in ["PI_OCCUPATION", "REASON_FOR_CLAIM"]:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown").replace("", "Unknown")
    return df


def add_bands(df: pd.DataFrame) -> pd.DataFrame:
    """Add descriptive bands used across the diagnostic tabs."""
    df = df.copy()
    df["AGE_BAND"] = pd.cut(
        df["PI_AGE"], [0, 30, 40, 50, 60, 70, 200],
        labels=["<30", "30-40", "40-50", "50-60", "60-70", "70+"],
    )
    df["INCOME_BAND"] = pd.cut(
        df["PI_ANNUAL_INCOME"], [-1, 100_000, 250_000, 500_000, 1e12],
        labels=["<=1L", "1-2.5L", "2.5-5L", ">5L"],
    )
    try:
        df["SUM_ASSURED_BAND"] = pd.qcut(
            df["SUM_ASSURED"], 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
    except Exception:
        df["SUM_ASSURED_BAND"] = pd.cut(df["SUM_ASSURED"], 4)
    return df


def rate_table(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Approval rate, count and lift versus the overall mean for a grouping."""
    overall = df["target"].mean()
    g = (df.groupby(by, observed=True)["target"]
           .agg(approval_rate="mean", n="count").reset_index())
    g["approval_rate"] = g["approval_rate"].round(4)
    g["lift_vs_overall"] = (g["approval_rate"] - overall).round(4)
    return g.sort_values("approval_rate")


# ---------------------------------------------------------------- feature eng
def _top_k(series: pd.Series, k: int = 10) -> pd.Series:
    top = series.value_counts().index[:k]
    return series.where(series.isin(top), "OTHER")


CAT_BASE = ["PI_GENDER", "PAYMENT_MODE", "EARLY_NON", "MEDICAL_NONMED"]
CAT_GROUPED = ["ZONE", "PI_OCCUPATION", "REASON_FOR_CLAIM", "PI_STATE"]
NUM_FEATURES = ["PI_AGE", "log_sum_assured", "log_income", "income_missing"]


def build_features(df: pd.DataFrame):
    """Engineer features and return (X, y, feature_names)."""
    d = df.copy()
    d["log_sum_assured"] = np.log1p(d["SUM_ASSURED"].fillna(d["SUM_ASSURED"].median()))
    d["log_income"] = np.log1p(d["PI_ANNUAL_INCOME"].fillna(0))
    d["income_missing"] = (d["PI_ANNUAL_INCOME"].fillna(0) == 0).astype(int)
    d["PI_AGE"] = d["PI_AGE"].fillna(d["PI_AGE"].median())
    for c in CAT_GROUPED:
        d[c + "_g"] = _top_k(d[c].astype(str))
    cat_cols = CAT_BASE + [c + "_g" for c in CAT_GROUPED]
    dummies = pd.get_dummies(d[cat_cols], drop_first=True)
    X = pd.concat([d[NUM_FEATURES], dummies], axis=1)
    return X, d["target"], list(X.columns)


def get_models():
    return {
        "KNN": KNeighborsClassifier(n_neighbors=15),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=10, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }


def train_and_evaluate(X, y, test_size=0.25, random_state=42):
    """Train all models, return (results dict, split tuple)."""
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state)
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)
    out = {}
    for name, model in get_models().items():
        scale = name == "KNN"
        a, b = (Xtr_s, Xte_s) if scale else (Xtr, Xte)
        model.fit(a, ytr)
        train_pred = model.predict(a)
        pred = model.predict(b)
        proba = model.predict_proba(b)[:, 1]
        fpr, tpr, _ = roc_curve(yte, proba)
        out[name] = {
            "model": model,
            "train_acc": accuracy_score(ytr, train_pred),
            "test_acc": accuracy_score(yte, pred),
            "precision": precision_score(yte, pred),
            "recall": recall_score(yte, pred),
            "f1": f1_score(yte, pred),
            "auc": roc_auc_score(yte, proba),
            "fpr": fpr, "tpr": tpr,
            "cm": confusion_matrix(yte, pred),
            "y_test": yte.values, "pred": pred, "proba": proba,
        }
    return out, (Xtr, Xte, ytr, yte)


def metrics_frame(results: dict) -> pd.DataFrame:
    rows = [{
        "Model": n, "Train Acc": r["train_acc"], "Test Acc": r["test_acc"],
        "Precision": r["precision"], "Recall": r["recall"],
        "F1": r["f1"], "ROC-AUC": r["auc"],
    } for n, r in results.items()]
    return pd.DataFrame(rows).round(3)
