# Findings — Claim Settlement Bias Analysis

**Dataset:** 1,790 death claims. **Overall approval rate: 68.0%** (1,218 approved, 572 repudiated).

## Headline: the process is biased, primarily along TEAM / ZONE lines.

### 1. Team / Zone — the dominant disparity (≈50 pp spread)
Approval rate by settlement team (n ≥ 40):

| Low-approval | rate | | High-approval | rate |
|---|---|---|---|---|
| JKB Jammu | 44% | | JKB Creditor | 97% |
| South | 45% | | Team Himalayan | 92% |
| ROI | 56% | | Team Amritsar | 91% |
| West | 58% | | UP Roar | 90% |
| Agency | 61% | | PNB Creditor | 86% |

Identical claim rules should not produce a 44% → 97% range. **This is the primary fairness concern to escalate.**

### 2. Payment mode
Single-premium 90% vs Quarterly 45% vs Half-Yearly 52% vs Annual 70%.

### 3. Operational underwriting flags
- Early 77% vs Non-early 63% (counter-intuitive — usually early claims get *more* scrutiny).
- Medical 81% vs Non-medical 66%.

### 4. Demographic / financial (milder)
- Income: >5L band 78% vs lower bands ~67% (richer policyholders approved more).
- Age: U-shaped — <30 ~80% and 70+ ~77% vs 30–60 core ~63–69%.
- Gender: Female 71% vs Male 67% (modest).

## Model results (25% hold-out test)

| Model | Train Acc | Test Acc | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| KNN | 0.746 | 0.696 | 0.734 | 0.869 | 0.796 | 0.687 |
| Decision Tree | 0.817 | 0.730 | 0.771 | 0.859 | 0.812 | 0.681 |
| Random Forest | 0.874 | 0.728 | 0.743 | 0.918 | 0.821 | 0.783 |
| Gradient Boosting | 0.844 | 0.739 | 0.766 | 0.889 | **0.822** | 0.774 |

- **Gradient Boosting** = best F1/accuracy; **Random Forest** = best ROC-AUC (0.783, most stable ranking).
- Decision Tree & Random Forest show the largest train–test gap → mild over-fitting; ensembles generalise best.
- Top predictors: **sum assured, age, occupation, income, payment mode** — operational/financial rather than protected demographics.

## Recommendation
Run a **matched audit**: compare low-approval vs high-approval teams on claims matched by reason, sum assured and age, to confirm whether the zone gap reflects genuine risk or inconsistent settlement discretion.
