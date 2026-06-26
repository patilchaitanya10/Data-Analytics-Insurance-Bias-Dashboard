# ⚖️ Claim Settlement Bias Dashboard

An interactive **Streamlit** dashboard that investigates whether a life-insurance
**death-claim settlement** process is biased, then trains four classifiers to
predict claim approval.

Built around `Insurance.csv` (1,790 claims). Target = `POLICY_STATUS`
(*Approved Death Claim* vs *Repudiate Death*).

## What it does
1. **Overview** – dataset shape, target balance, missing values.
2. **Descriptive** – cross-tabulation of every categorical against `POLICY_STATUS`.
3. **Diagnostic (bias)** – approval rates by **age, income, gender and team/zone**,
   highlighting groups below the overall average.
4. **Feature engineering** – numeric cleaning, log transforms, missing-income flag,
   high-cardinality grouping, one-hot encoding, scaling for KNN.
5. **Models & Metrics** – **KNN, Decision Tree, Random Forest, Gradient Boosting**
   with train/test accuracy, precision, recall, F1, ROC-AUC and feature importance.
6. **ROC & Confusion** – ROC curves for all models plus a confusion matrix each.
7. **Findings** – data-grounded narrative on where the bias lives.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Then open http://localhost:8501. A copy of the dataset ships in `data/Insurance.csv`,
or upload your own CSV from the sidebar (same columns).

## Deploy on Streamlit Community Cloud (free)
1. Push this folder to a **public GitHub repo**.
2. Go to https://share.streamlit.io → **New app**.
3. Pick your repo/branch, set **Main file path** = `app.py`, click **Deploy**.
   `requirements.txt` is installed automatically.

## Push to GitHub
```bash
git init
git add .
git commit -m "Claim settlement bias dashboard"
git branch -M main
git remote add origin https://github.com/<you>/claim-bias-dashboard.git
git push -u origin main
```

## Files
| File | Purpose |
|------|---------|
| `app.py` | Streamlit UI (7 tabs) |
| `utils.py` | Data cleaning, feature engineering, model training/eval |
| `data/Insurance.csv` | Sample dataset |
| `FINDINGS.md` | Written analysis summary |
| `requirements.txt` | Dependencies |

## Notes
- Models train **live** in-app (cached) so results are fully reproducible.
- `1 = Approved`, `0 = Repudiated` throughout.
