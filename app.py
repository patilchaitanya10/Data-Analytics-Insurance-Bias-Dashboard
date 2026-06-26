"""
Claim Settlement Bias Dashboard
================================
Streamlit app to investigate possible bias in death-claim settlement.
Run:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

import utils as U

st.set_page_config(page_title="Claim Settlement Bias Dashboard",
                   layout="wide", page_icon="⚖️")

sns.set_style("whitegrid")
PALETTE = ["#2563eb", "#dc2626", "#16a34a", "#d97706"]


# --------------------------------------------------------------- data loading
@st.cache_data(show_spinner=False)
def _load(file):
    return U.load_data(file)

st.sidebar.title("⚖️ Claim Bias Dashboard")
st.sidebar.markdown(
    "Investigate whether death-claim settlement is biased by **age, income, "
    "team/zone or gender**, then train ML models to predict approval.")
uploaded = st.sidebar.file_uploader("Upload Insurance CSV", type=["csv"])

DEFAULT = "data/Insurance.csv"
source = uploaded if uploaded is not None else DEFAULT
try:
    df = _load(source)
except FileNotFoundError:
    st.warning("Upload the Insurance CSV in the sidebar to begin.")
    st.stop()

df_b = U.add_bands(df)
overall = df["target"].mean()

st.sidebar.metric("Records", f"{len(df):,}")
st.sidebar.metric("Overall approval rate", f"{overall:.1%}")
st.sidebar.caption("Target: 1 = Approved Death Claim, 0 = Repudiate Death")

tabs = st.tabs([
    "1 · Overview",
    "2 · Descriptive (cross-tabs)",
    "3 · Diagnostic (bias)",
    "4 · Feature Engineering",
    "5 · Models & Metrics",
    "6 · ROC & Confusion",
    "7 · Findings",
])

# =========================================================== 1. OVERVIEW
with tabs[0]:
    st.header("Dataset overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", f"{len(df):,}")
    c2.metric("Approved", f"{int(df['target'].sum()):,}")
    c3.metric("Repudiated", f"{int((1-df['target']).sum()):,}")
    c4.metric("Approval rate", f"{overall:.1%}")

    st.subheader("Target distribution")
    fig, ax = plt.subplots(figsize=(5, 3))
    df["POLICY_STATUS"].value_counts().plot.bar(ax=ax, color=PALETTE[:2])
    ax.set_ylabel("count"); ax.set_xlabel("")
    plt.xticks(rotation=0)
    st.pyplot(fig, use_container_width=False)

    st.subheader("Sample of the data")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Missing values")
    miss = df.isna().sum()
    st.dataframe(miss[miss > 0].rename("missing").to_frame(), use_container_width=False)

# =========================================================== 2. DESCRIPTIVE
with tabs[1]:
    st.header("Descriptive analysis · cross-tabulation vs POLICY_STATUS")
    st.caption("Counts and row-normalised approval share for each category.")

    cat_cols = ["PI_GENDER", "PAYMENT_MODE", "EARLY_NON", "MEDICAL_NONMED",
                "ZONE", "PI_OCCUPATION", "PI_STATE", "REASON_FOR_CLAIM"]
    pick = st.selectbox("Variable to cross-tabulate", cat_cols)

    ct = pd.crosstab(df[pick], df["POLICY_STATUS"])
    ct_pct = pd.crosstab(df[pick], df["POLICY_STATUS"], normalize="index").round(3)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Counts**")
        st.dataframe(ct, use_container_width=True)
    with col2:
        st.markdown("**Row % (share within each category)**")
        st.dataframe(ct_pct, use_container_width=True)

    st.subheader(f"Approval rate by {pick}")
    rt = U.rate_table(df, pick)
    if len(rt) > 25:
        rt = pd.concat([rt.head(12), rt.tail(12)])
    fig, ax = plt.subplots(figsize=(8, max(3, 0.35 * len(rt))))
    colors = ["#dc2626" if v < overall else "#16a34a" for v in rt["approval_rate"]]
    ax.barh(rt[pick].astype(str), rt["approval_rate"], color=colors)
    ax.axvline(overall, color="black", ls="--", lw=1, label=f"overall {overall:.2f}")
    ax.set_xlabel("approval rate"); ax.legend()
    st.pyplot(fig, use_container_width=True)

# =========================================================== 3. DIAGNOSTIC
with tabs[2]:
    st.header("Diagnostic analysis · where is settlement biased?")
    st.caption("Approval rate vs the overall mean. Red = below average "
               "(harder to get a claim approved), green = above average.")

    def bias_block(col, title):
        st.subheader(title)
        rt = U.rate_table(df_b, col)
        c1, c2 = st.columns([1.1, 1])
        with c1:
            st.dataframe(rt.rename(columns={col: "group"}), use_container_width=True)
        with c2:
            fig, ax = plt.subplots(figsize=(5, 3))
            colors = ["#dc2626" if v < overall else "#16a34a" for v in rt["approval_rate"]]
            ax.bar(rt[col].astype(str), rt["approval_rate"], color=colors)
            ax.axhline(overall, color="black", ls="--", lw=1)
            ax.set_ylabel("approval rate"); plt.xticks(rotation=45, ha="right")
            st.pyplot(fig, use_container_width=True)
        spread = rt["approval_rate"].max() - rt["approval_rate"].min()
        st.info(f"Spread (max − min approval rate) = **{spread:.1%}**")

    bias_block("AGE_BAND", "🎂 Age-wise")
    bias_block("INCOME_BAND", "💰 Income-wise")
    bias_block("PI_GENDER", "🚻 Gender-wise")

    st.subheader("🏢 Team / Zone-wise (n ≥ 30)")
    z = U.rate_table(df, "ZONE")
    z = z[z["n"] >= 30]
    fig, ax = plt.subplots(figsize=(9, max(3, 0.35 * len(z))))
    colors = ["#dc2626" if v < overall else "#16a34a" for v in z["approval_rate"]]
    ax.barh(z["ZONE"].astype(str), z["approval_rate"], color=colors)
    ax.axvline(overall, color="black", ls="--", lw=1, label=f"overall {overall:.2f}")
    ax.set_xlabel("approval rate"); ax.legend()
    st.pyplot(fig, use_container_width=True)
    st.dataframe(z, use_container_width=True)
    st.info(f"Zone spread = **{(z['approval_rate'].max()-z['approval_rate'].min()):.1%}** "
            "— the single largest disparity in the data.")

    st.subheader("Other operational factors")
    cc = st.columns(2)
    for col, c in zip(["EARLY_NON", "MEDICAL_NONMED", "PAYMENT_MODE"], cc * 2):
        rt = U.rate_table(df, col)
        with c:
            st.markdown(f"**{col}**")
            st.dataframe(rt, use_container_width=True)

# =========================================================== 4. FEATURE ENG
with tabs[3]:
    st.header("Feature engineering")
    st.markdown("""
Steps applied before model training:
- **Target**: `POLICY_STATUS` → 1 (Approved) / 0 (Repudiated).
- **Numeric cleaning**: strip commas from `SUM_ASSURED`, `PI_ANNUAL_INCOME`.
- **Log transforms**: `log_sum_assured`, `log_income` (both heavily right-skewed).
- **Missing-income flag**: `income_missing` (≈ 60% of incomes are recorded as 0).
- **High-cardinality grouping**: `ZONE`, `PI_OCCUPATION`, `REASON_FOR_CLAIM`,
  `PI_STATE` collapsed to their top-10 levels + `OTHER`.
- **One-hot encoding** of all categoricals (drop-first).
- **Standardisation** applied for KNN (distance based); tree/boosting models use raw values.
""")
    X, y, names = U.build_features(df)
    st.metric("Engineered feature count", X.shape[1])
    st.dataframe(X.head(10), use_container_width=True)
    st.session_state["X"], st.session_state["y"] = X, y

# =========================================================== 5. MODELS
@st.cache_resource(show_spinner="Training KNN, Decision Tree, Random Forest, GBM…")
def _train(_X, _y):
    return U.train_and_evaluate(_X, _y)

with tabs[4]:
    st.header("Supervised classification · KNN, Decision Tree, Random Forest, GBM")
    X, y, _ = U.build_features(df)
    results, split = _train(X, y)
    st.session_state["results"] = results

    mf = U.metrics_frame(results)
    st.subheader("Performance summary")
    st.dataframe(
        mf.style.format({c: "{:.3f}" for c in mf.columns if c != "Model"})
                .background_gradient(cmap="Greens", subset=["Test Acc", "F1", "ROC-AUC"]),
        use_container_width=True)

    st.subheader("Train vs Test accuracy (over-fit check)")
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(mf)); w = 0.35
    ax.bar(x - w/2, mf["Train Acc"], w, label="Train", color="#93c5fd")
    ax.bar(x + w/2, mf["Test Acc"], w, label="Test", color="#2563eb")
    ax.set_xticks(x); ax.set_xticklabels(mf["Model"], rotation=20)
    ax.set_ylabel("accuracy"); ax.legend(); ax.set_ylim(0, 1)
    st.pyplot(fig, use_container_width=True)

    st.subheader("Precision / Recall / F1")
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(mf)); w = 0.25
    for i, (m, c) in enumerate(zip(["Precision", "Recall", "F1"], PALETTE)):
        ax.bar(x + (i-1)*w, mf[m], w, label=m, color=c)
    ax.set_xticks(x); ax.set_xticklabels(mf["Model"], rotation=20)
    ax.set_ylim(0, 1); ax.legend()
    st.pyplot(fig, use_container_width=True)

    rf = results["Random Forest"]["model"]
    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(15)
    st.subheader("Top drivers (Random Forest importance)")
    fig, ax = plt.subplots(figsize=(8, 5))
    imp[::-1].plot.barh(ax=ax, color="#2563eb")
    ax.set_xlabel("importance")
    st.pyplot(fig, use_container_width=True)

# =========================================================== 6. ROC & CM
with tabs[5]:
    st.header("ROC curves & confusion matrices")
    results = st.session_state.get("results")
    if results is None:
        st.info("Open the **Models & Metrics** tab first to train the models.")
        st.stop()

    st.subheader("ROC curves (model stability)")
    fig, ax = plt.subplots(figsize=(6, 6))
    for (name, r), c in zip(results.items(), PALETTE):
        ax.plot(r["fpr"], r["tpr"], color=c, lw=2, label=f"{name} (AUC={r['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    st.pyplot(fig, use_container_width=False)

    st.subheader("Confusion matrices (test set)")
    cols = st.columns(4)
    for (name, r), col in zip(results.items(), cols):
        with col:
            st.markdown(f"**{name}**")
            fig, ax = plt.subplots(figsize=(3, 3))
            sns.heatmap(r["cm"], annot=True, fmt="d", cmap="Blues", cbar=False,
                        xticklabels=["Repud.", "Appr."],
                        yticklabels=["Repud.", "Appr."], ax=ax)
            ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
            st.pyplot(fig, use_container_width=True)

# =========================================================== 7. FINDINGS
with tabs[6]:
    st.header("Findings")
    results = st.session_state.get("results")
    st.markdown(f"""
### Is the claim settlement process biased? — **Yes, on operational lines.**

**Overall approval rate:** {overall:.1%} ({int(df['target'].sum()):,} of {len(df):,} claims approved).

#### 1. Team / Zone is the strongest bias signal
Approval rates by settlement team range from **~44% (JKB Jammu, South)** to
**>90% (Team Himalayan, Team Amritsar, JKB Creditor ~97%)** — a spread of roughly
**50 percentage points** for claims that should be judged on identical rules.
This is the clearest evidence of inconsistent settlement behaviour.

#### 2. Payment mode
**Single-premium** policies are approved ~90% of the time while **Quarterly**
(~45%) and **Half-Yearly** (~52%) are far lower — likely tied to early/lapse risk
but worth auditing for fairness.

#### 3. Early vs Non-early & Medical
- **Early claims** approve at ~77% vs **Non-early ~63%** (counter-intuitive — usually early claims face *more* scrutiny; worth probing).
- **Medically underwritten** policies approve at ~81% vs **non-medical ~66%**.

#### 4. Income & Age (milder, but present)
- Approval rises with income: **>5L band ~78%** vs lower bands ~67%.
- Age shows a U-shape: youngest (<30, ~80%) and oldest (70+, ~77%) approve more
  than the 30–60 core (~63–69%).
- **Gender** difference is modest: Female ~71% vs Male ~67%.

#### 5. Model behaviour
""")
    if results is not None:
        mf = U.metrics_frame(results)
        best = mf.loc[mf["F1"].idxmax(), "Model"]
        best_auc = mf.loc[mf["ROC-AUC"].idxmax(), "Model"]
        st.dataframe(mf, use_container_width=True)
        st.markdown(f"""
- All four models cluster around **70–74% test accuracy**, **F1 ≈ 0.80–0.82**.
- **{best}** gives the best F1; **{best_auc}** the best ROC-AUC (~0.78), i.e. the
  most stable ranking of approve vs repudiate.
- Decision Tree / Random Forest show higher train-vs-test gaps → mild over-fitting;
  the ensembles generalise best.
- The most predictive features are **sum assured, age, occupation, income and
  payment mode** — note these are *operational/financial*, not the demographic
  protected attributes, which is reassuring but the **zone disparity remains the
  key fairness concern to escalate.**

#### Recommendation
Audit the **low-approval teams/zones** against the high-approval ones on a matched
set of claims (same reason, sum assured, age) to confirm whether the gap is driven
by genuine risk differences or by inconsistent settlement discretion.
""")
