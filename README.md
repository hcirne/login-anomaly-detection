# Login Risk Scoring with Risk-Based Authentication (RBA)

Each login attempt gets a **risk score** between 0 and 1. Two thresholds turn the score into
**Allow / Ask for 2FA / Block**, the same way a risk-based authentication system would.

**Live demo:** https://app-anomaly-detection.streamlit.app

| | |
|---|---|
| Task | Binary classification (is this login coming from an attacker IP?) |
| Data | RBA login dataset, Wiefling et al. (2022), 33M synthetic logins |
| Baseline | Logistic Regression, test ROC-AUC **0.855** |
| Final model | XGBoost on 14 selected features, test ROC-AUC **0.858** |
| Decision | Allow below 0.222, 2FA from 0.222, Block from 0.361 |
| App | Streamlit (single login, batch CSV, model card) |

---

## Contents

1. [Problem statement](#1-problem-statement)
2. [Dataset](#2-dataset)
3. [Repository structure](#3-repository-structure)
4. [Installation and setup](#4-installation-and-setup)
5. [Usage](#5-usage)
6. [Data pipeline](#6-data-pipeline)
7. [Models: baseline vs final](#7-models-baseline-vs-final)
8. [Results](#8-results)
9. [Diagnostics](#9-diagnostics)
10. [Limitations](#10-limitations)
11. [Team and task division](#11-team-and-task-division)
12. [Credits](#12-credits)

---

## 1. Problem statement

An online service has to decide, for **every login**, whether to let the user in, ask for a second factor (2FA)
or block the attempt. Asking everyone for 2FA annoys normal users; asking no one lets attackers in.
Risk-based authentication (RBA) solves this by scoring each login and only adding friction when the risk is high.

* **Target:** `Is Attack IP`, the login came from an IP address found in a known attacker data set.
* **Secondary check:** `Is Account Takeover` (ATO). There are very few ATO rows, so we only check how many the final model flags.
* **Why not accuracy?** About 90% of logins are normal. A model that always says "normal" is ~90% accurate and catches no attack.
  We use precision, recall, F1 and ROC-AUC instead, and tune the thresholds on validation.

## 2. Dataset

* **Source:** [Login Data Set for Risk-Based Authentication](https://zenodo.org/records/6782156)
  (also on [Kaggle](https://www.kaggle.com/datasets/dasgroup/rba-dataset)), Wiefling et al., 2022, CC BY 4.0.
* **Size:** 33M logins of a large Norwegian online service, Feb 2020 to Feb 2021. The zip is about 1.1 GB.
* **Columns used:** login timestamp, user ID, round-trip time (RTT), IP, country, ASN, user agent
  (device type, OS, browser), login successful, Is Attack IP, Is Account Takeover.
* **Synthetic data:** the values are realistic but generated, so the conclusions are about the method, not about real-world security.

**Sample.** 33M rows do not fit in memory, so the zip is read in chunks and we keep **all logins of 3% of users**
(plus every user with an account takeover). Keeping whole users keeps each user's login history complete,
which the history features need. Result: **518,012 logins from 129,282 users**, 8.46% from an attack IP.

**Preprocessed dataset.** `data/processed/rba_processed_sample.parquet` holds 200,000 cleaned rows with
all engineered features, the target and the train/val/test split label. The raw zip is not in the repo
(too large); the notebook downloads it from Zenodo if it is missing.

## 3. Repository structure

```
login-anomaly-detection/
├── rba_final_notebook.ipynb      # full pipeline: load, clean, EDA, features, models, evaluation, export
├── app.py                        # Streamlit app (live demo)
├── requirements.txt              # pinned package versions
├── models/
│   ├── final_model.joblib        # preprocessing + XGBoost in one sklearn Pipeline
│   └── meta.json                 # features, thresholds, fill values, test metrics
├── data/
│   ├── raw/                      # rba-dataset.zip goes here (not committed)
│   └── processed/
│       └── rba_processed_sample.parquet
└── reports/
    ├── results_test.csv          # every model on the test set
    ├── train_val_test_scores.csv # overfitting check
    ├── silhouette_table.csv      # clustering scores
    └── figures/                  # all plots from the notebook
```

## 4. Installation and setup

Requirements: Python 3.12 or newer, and about 8 GB of RAM to run the notebook on the full sample.

```bash
git clone https://github.com/hcirne/login-anomaly-detection.git
cd login-anomaly-detection

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install jupyter matplotlib     # only needed for the notebook
```

**Data (only for the notebook).** Either put `rba-dataset.zip` in `data/raw/`, or let the notebook download it
from Zenodo on the first run (checked with an MD5 hash). The app does not need the raw data.

## 5. Usage

### Run the app

```bash
streamlit run app.py
```

Or use the live version: https://app-anomaly-detection.streamlit.app

The app has three tabs:

* **Score a login:** fill in one login (country, ASN, device, hour, RTT, ...) and the user's history
  (number of earlier logins, new country/ASN/device, hours since the last login, earlier failed logins).
  The app shows the risk score and the decision. The buttons **Random normal login** / **Random attack login**
  load a real row from the test set to start from. Example: load a normal login, then tick
  **New country for this user** or change the country, and watch the score go up.
* **Batch (CSV):** upload a CSV with one login per row and download it back with `risk_score` and `decision` columns.
  An example CSV with 20 test logins can be downloaded from the tab.
* **Model card:** test metrics, thresholds and the main figures.

### Use the model in Python

```python
import json, joblib, pandas as pd

model = joblib.load("models/final_model.joblib")
meta = json.load(open("models/meta.json"))

logins = pd.read_parquet("data/processed/rba_processed_sample.parquet")
test = logins[logins["split"] == "test"]

risk = model.predict_proba(test[meta["features"]])[:, 1]
t = meta["thresholds"]
decision = pd.cut(risk, [0, t["twofa_from"], t["block_from"], 1],
                  labels=["Allow", "2FA", "Block"], right=False, include_lowest=True)
print(decision.value_counts())
```

### Re-run the notebook

```bash
jupyter notebook rba_final_notebook.ipynb     # then Run All
```

The notebook also runs on Google Colab. Paths and the sample size can be changed with environment variables:

| variable | default | meaning |
|---|---|---|
| `RBA_ZIP` | `data/raw/rba-dataset.zip` | path to the raw zip |
| `RBA_USER_PCT` | `3` | % of users to keep in the sample |
| `RBA_FAST` | `0` | `1` = quick smoke test on fewer rows |

A full run rewrites `models/`, `reports/`, `data/processed/` and `requirements.txt`.

## 6. Data pipeline

All statistics are fit on **train only**; every tuning, threshold and model decision uses **validation**;
the **test set is used once**, at the end (notebook §17).

**Cleaning (§3).** Parse timestamps, sort by time, fix types. RTT is missing for 93.9% of logins, so we keep a
`rtt_missing` flag and fill the gaps with the train median (536 ms). Unknown device/OS values become the level `unknown`.

**EDA (§4, §6).** Main findings:

* Attack rate peaks at about **19% between 2 and 4 am**, against 4-8% during the day.
* **US logins are ~29% attacks**, Norwegian logins ~1% (it is a Norwegian service).
* Mobile logins are ~12% attacks, desktop and tablet ~2%.
* Attack IPs fail to log in much more often (56% success vs 75%), which fits password guessing.
* RTT barely separates the classes.

![EDA](reports/figures/04_eda.png)

**Feature engineering (§5).** RBA compares a login with the **user's own past**, so most features are built from history.
They only look backwards in time, so no future information leaks in.

| feature | meaning |
|---|---|
| `user_login_count`, `is_first_login` | how many logins the user had before this one |
| `is_new_country`, `is_new_asn`, `is_new_device` | first time this user logs in from this country / network / device |
| `hours_since_last_login` | gap since the user's previous login |
| `prior_fail_count` | earlier failed logins of this user |
| `hour`, `dayofweek`, `is_night`, `is_weekend` | time of the login |
| `rtt_ms`, `rtt_missing` | round-trip time and its missing flag |
| `country`, `asn`, `device_type`, `os_family`, `browser_family` | categorical login context |

![New feature attack rates](reports/figures/06_new_feature_attack_rates.png)

**Time split (§7).** Train on the past, test on the future (a shuffled split would let the model see the future).

| split | rows | period | attack rate |
|---|---|---|---|
| train | 362,608 | Feb 2020 – Nov 2020 | 7.71% |
| validation | 77,702 | Nov 2020 – Dec 2020 | 10.27% |
| test | 77,702 | Dec 2020 – Feb 2021 | 10.16% |

**Preprocessing (§8).** One `ColumnTransformer`, fit on train: numeric columns are standardised, categorical columns are
one-hot encoded (top 30 levels + `Other`). 19 raw columns become 135 model columns. It is part of the saved pipeline,
so the app feeds raw values straight in.

## 7. Models: baseline vs final

One model per idea, all from the course material:

| model | role |
|---|---|
| Dummy (most frequent) | shows the accuracy trap: ~90% accuracy, 0 recall |
| **Logistic Regression** | **baseline**; high-bias model |
| Decision tree (full) | high-variance model (overfits) |
| Decision tree (pruned) | regularised tree; `max_depth` and `min_samples_leaf` tuned by grid search on validation |
| Random Forest | bagging: many decorrelated trees averaged, lower variance; reports the OOB score |
| XGBoost | boosting: trees added one by one on the errors, lower bias; grid search + early stopping on validation |
| **XGBoost (selected features)** | **final model** |

**Hyperparameter tuning.** Grid search on the fixed, time-ordered validation set (shuffled cross-validation would leak the future).
The final XGBoost uses `max_depth=7`, `learning_rate=0.05` and **183 boosting rounds** (picked by early stopping).

**Feature selection (§14).** Permutation importance on validation. Features with importance ≤ 0 were dropped
(`hour`, `is_new_asn`, `device_type`, `is_first_login`, `is_weekend`), and XGBoost was refit on the remaining **14 features**.
Validation ROC-AUC stayed the same (0.8732 vs 0.8731).

**Final choice (§15).** Highest validation ROC-AUC; if several models are within 0.002, take the simplest.
XGBoost and XGBoost with selected features tie, so the one with fewer features wins.

**Thresholds (§16).** Instead of re-weighting classes, the imbalance is handled with two thresholds chosen on validation:

* **2FA from 0.222:** the threshold with the best F1.
* **Block from 0.361:** the lowest threshold where at most **1% of normal logins** get blocked.

**Unsupervised view (§13).** K-means (elbow + silhouette) and DBSCAN (noise points treated as anomalies) were compared
with the attack label. The K-means cluster ID was also tested as a feature but did not improve validation, so it was not kept.

## 8. Results

### Test set (touched once)

| model | threshold | accuracy | precision | recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Dummy (most frequent) | 0.5 | 0.898 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic Regression | 0.5 | 0.902 | 0.722 | 0.065 | 0.119 | 0.855 |
| Logistic Regression | tuned 0.201 | 0.773 | 0.293 | 0.872 | 0.438 | 0.855 |
| Decision tree (full) | 0.5 | 0.857 | 0.283 | 0.263 | 0.273 | 0.681 |
| Decision tree (pruned) | tuned 0.259 | 0.775 | 0.295 | 0.870 | 0.440 | 0.851 |
| Random Forest | tuned 0.216 | 0.775 | 0.295 | 0.871 | 0.441 | 0.857 |
| XGBoost | tuned 0.209 | 0.775 | 0.295 | 0.871 | 0.441 | **0.858** |
| **Final, 2FA threshold** | 0.222 | 0.776 | 0.295 | **0.869** | **0.440** | **0.858** |
| **Final, Block threshold** | 0.361 | 0.899 | 0.522 | 0.097 | 0.164 | **0.858** |

Full table: [`reports/results_test.csv`](reports/results_test.csv).

**What this means**

* At the 2FA threshold the final model sends **87% of attacks** to 2FA or Block, while **1% of normal logins** are blocked.
  The price is friction: about 23% of normal logins get at least a 2FA challenge.
* Moving the threshold from 0.5 to the tuned value raises recall from 7% to 87%. Accuracy drops, but accuracy is the wrong metric here.
* The ensembles beat the baseline only slightly (0.858 vs 0.855 ROC-AUC). Most of the signal is in a few features
  (country, ASN), which a linear model can already use. The gain of the final model is small, and we report it as such.

### Figures

| ROC and PR curves | Confusion matrices |
|---|---|
| ![ROC](reports/figures/17_roc_pr_test.png) | ![Confusion matrices](reports/figures/17_confusion_matrices.png) |

| Metrics vs threshold | Permutation importance |
|---|---|
| ![Threshold](reports/figures/16_metrics_vs_threshold.png) | ![Importance](reports/figures/14_feature_importance.png) |

All other plots are in [`reports/figures/`](reports/figures/).

### Clustering

| method | clusters | silhouette |
|---|---|---|
| K-means (k=2) | 2 | 0.279 |
| DBSCAN (noise excluded) | 8 | 0.085 |

## 9. Diagnostics

**Bias-variance (§11, §16.3).**

| model | train ROC-AUC | val ROC-AUC | reading |
|---|---|---|---|
| Logistic Regression | 0.892 | 0.868 | small gap, flat learning curve: **high bias** |
| Decision tree (full) | 0.995 | 0.690 | huge gap: **high variance** (memorises train) |
| Decision tree (pruned) | 0.891 | 0.865 | pruning closes the gap |
| Final XGBoost | 0.904 | 0.873 | best validation score, small gap |

| Validation curve (tree depth) | Learning curves |
|---|---|
| ![Validation curve](reports/figures/11_validation_curve_tree_depth.png) | ![Learning curve](reports/figures/11_learning_curve_full_tree.png) |

**Leakage check (§18.2).** Attackers reuse IPs, and about 55% of test rows come from an IP already seen in train.
IP is not a feature, but country and ASN can partly stand in for it. Test ROC-AUC on rows whose IP was **never seen in train is 0.814**
(vs 0.778 on seen IPs and 0.858 overall), so the model still ranks unseen attackers well. However, recall on unseen IPs is only 19%:
new attackers are much harder to catch than repeat ones.

**Error inspection (§18.1).** False positives and misses broken down by device type, country and hour (see `18_errors_by_hour.png`).

**Account takeovers (§18.3).** The model was never trained on ATO. Of the 8 takeovers in validation + test,
5 are sent to 2FA or Block and 4 are blocked.

**Partial dependence (§18.4).** Shows how the risk score changes with the top features (`18_pdp_top_features.png`).
Country is by far the most important feature (permutation importance ~0.25), followed by ASN (~0.05).

**Trade-offs.**

* *Performance vs explainability:* the pruned tree is almost as good (0.851) and anyone can read it; XGBoost is slightly better but a black box.
* *Security vs friction:* lower thresholds catch more attacks but ask more normal users for 2FA. The Block threshold is
  strict on purpose (1% false positives), so it only catches about 10% of attacks; the rest are handled by 2FA.

## 10. Limitations

* The data is **synthetic**, so the scores say how well the method works, not how secure a real service would be.
* Much of the signal is **where** the login comes from (country, ASN). The model is weaker on attackers from new networks.
* The attack rate **drifts** over time (7.7% in train, ~10% later), so in practice the model and thresholds would need regular retraining.
* We use a 3% user sample (518k rows), not all 33M rows, because of memory limits.

## 11. Team and task division

| member | responsibilities |
|---|---|
| **Mariana Naumenko** | problem statement, data loading and sampling, cleaning, EDA, feature engineering, time split, preprocessing pipeline, evaluation helpers, baseline (Dummy + Logistic Regression), clustering, test evaluation |
| **Henrique Cirne** | decision trees and bias-variance analysis, ensembles (Random Forest, XGBoost) and tuning, feature selection, final model choice and thresholds, diagnostics (errors, leakage, ATO, partial dependence), export, Streamlit app and deployment |

## 12. Credits
Data: S. Wiefling, P. R. Jørgensen, S. Thunem, L. Lo Iacono. *Pump Up Password Security! Evaluating and Enhancing Risk-Based Authentication on a Real-World Large-Scale Online Service.* ACM Transactions on Privacy and Security, 2022. doi: [10.1145/3546069](https://doi.org/10.1145/3546069). Dataset: [Zenodo record 6782156](https://zenodo.org/records/6782156), CC BY 4.0.
