# 💳 Credit Card Fraud Detection System

A beginner-friendly machine-learning project that detects fraudulent credit card
transactions and shows the results in an interactive **Streamlit** dashboard.

- **Models compared:** Logistic Regression, Random Forest, XGBoost
- **Class imbalance handled with:** SMOTE
- **Metrics:** Precision, Recall, F1-Score, ROC-AUC (+ confusion matrix & ROC curves)
- **Data:** a realistic *synthetic* dataset is generated automatically - no Kaggle download needed

---

## 📁 Project structure

```
credit-card-fraud-detection/
├── app.py                  # Streamlit dashboard (3 tabs)
├── train.py                # Trains, compares and saves the models
├── config.py               # Shared paths and feature names
├── requirements.txt        # Exact dependency versions
├── README.md
├── .streamlit/config.toml  # UI theme colours
├── data/
│   ├── generate_data.py    # Synthetic dataset generator
│   └── transactions.csv    # Generated data (50,000 rows, 1.5% fraud)
├── models/                 # Created by train.py (.pkl files)
└── outputs/                # Created by train.py (metrics + plots)
```

---

## 🚀 Quick start

> Requires **Python 3.9 - 3.12**.

### 1. (Recommended) Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Mac / Linux
venv\Scripts\activate           # Windows
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the models
```bash
python train.py
```
This will (if needed) generate `data/transactions.csv`, apply SMOTE, train all
three models, print their scores, and save:
- `models/best_model.pkl`, `models/scaler.pkl` (+ one `.pkl` per model)
- `outputs/results.json`, `outputs/confusion_matrices.png`, `outputs/roc_curves.png`

To regenerate the dataset on its own: `python data/generate_data.py`

### 4. Launch the app
```bash
streamlit run app.py
```
Your browser opens at http://localhost:8501.

---

## 🖥️ What's in the app?

| Tab | What you can do |
|-----|-----------------|
| **🔍 Predict Transaction** | Enter a transaction (amount, hour, distance, chip/PIN...) and instantly get **Fraud / Legitimate**, the fraud probability and a Low/Medium/High risk badge. Use the example buttons to try a typical vs. suspicious purchase. |
| **📊 Model Comparison** | Sortable metrics table for all 3 models, bar chart, confusion matrix (pick any model) and ROC curves. |
| **📈 EDA & Data Insights** | Class imbalance **before vs. after SMOTE**, amount distributions, fraud rate by hour, feature correlations. |

The sidebar lets you switch the prediction model and move the **fraud threshold**.

---

## 🧠 How it works (pipeline)

1. **Generate data** - 50,000 transactions, ~1.5% fraud, with realistic differences
   (fraud is bigger, at night, far from home, online, without chip/PIN).
2. **Train/test split (80/20, stratified)** - the test set is a "final exam" the models never see.
3. **StandardScaler** - puts all features on a similar scale (fit on training data only to avoid leakage).
4. **SMOTE on the training set only** - balances fraud vs. legitimate examples.
5. **Train 3 models** and evaluate each on the untouched test set.
6. **Save the best model** (highest F1-score) and the scaler with `joblib`.

---

## 🎓 Interview prep: the key concepts in simple words

### The problem: class imbalance
Only ~1.5% of transactions are fraud. A useless model that always says "legitimate"
would be **98.5% accurate** - yet catch **zero** fraud. That is why we *don't* rely on
accuracy and why we need SMOTE plus better metrics.

### SMOTE (Synthetic Minority Over-sampling Technique)
- **What:** Creates *new, artificial* examples of the minority class (fraud).
- **How:** Pick a real fraud point, find its nearest fraud neighbours (k-NN), then create a
  new point somewhere on the line between them.
- **Why:** The model sees a balanced dataset, so it can't win by ignoring fraud.
- **vs. random oversampling:** Random oversampling just *copies* rows (risk of overfitting);
  SMOTE creates slightly *different* new rows.
- **Golden rule:** apply SMOTE **only to the training data**, *after* the split. Applying it
  before splitting leaks synthetic copies of test data into training and gives fake-good scores.
- **Downsides:** can create unrealistic points or amplify noise; other options are
  class weights (`class_weight`, `scale_pos_weight`), undersampling, or threshold tuning.

### Precision and Recall
Using the confusion matrix (TP = fraud caught, FP = false alarm, FN = fraud missed):

- **Precision = TP / (TP + FP)** - *"When we cry fraud, how often are we right?"*
  Low precision → many annoyed customers with blocked cards.
- **Recall = TP / (TP + FN)** - *"Of all real fraud, how much did we catch?"*
  Low recall → fraudsters get away with money.
- **F1-Score = 2 · (P · R) / (P + R)** - one number balancing both (harmonic mean,
  so it is low if either one is low).
- **Trade-off:** lowering the decision threshold raises recall but lowers precision (try the
  sidebar slider!). Banks usually prefer **high recall**, as a missed fraud is costlier than a
  declined legitimate payment - but too many false alarms also hurt customers.

### ROC-AUC
- The **ROC curve** plots *True Positive Rate (recall)* against *False Positive Rate* at
  **every possible threshold**.
- **AUC** = area under that curve. **1.0 = perfect, 0.5 = random guessing.**
- Intuition: *the probability that the model gives a random fraud a higher score than a
  random legitimate transaction.*
- It is **threshold-independent**, so it measures ranking quality. With extreme imbalance
  also look at the **Precision-Recall curve**, because ROC-AUC can look optimistic.

### Likely interview questions
- **Why not use accuracy?** Because of imbalance - see above.
- **Why scale features?** Logistic Regression is sensitive to feature scale; tree models are not
  (but scaling doesn't hurt).
- **Why fit the scaler on the training set only?** To avoid data leakage.
- **Why compare three models?** Logistic Regression = simple, explainable baseline; Random
  Forest = robust non-linear model (bagging); XGBoost = boosting, often the strongest on tabular data.
- **What is `stratify=y`?** Keeps the same fraud percentage in the train and test splits.
- **How would you improve it?** Real data, feature engineering (e.g. spending velocity),
  hyper-parameter tuning, cross-validation, cost-sensitive learning, threshold tuning,
  model monitoring for concept drift, explainability with SHAP.

---

## 🛠️ Troubleshooting

| Problem | Fix |
|---------|-----|
| App says "No trained model found" | Run `python train.py` first. |
| `ModuleNotFoundError` | Activate your virtual environment and run `pip install -r requirements.txt`. |
| Install fails on a very new Python (3.13+) | Use Python 3.11 or 3.12. |
| Mac: XGBoost asks for `libomp` | Run `brew install libomp`. |

## 🔧 Ideas to extend
- Plug in the real Kaggle *Credit Card Fraud* dataset (keep a `Class` column and update `FEATURES` in `config.py`).
- Add hyper-parameter tuning with `GridSearchCV` / `RandomizedSearchCV`.
- Add SHAP explanations to the Predict tab.
- Add CSV upload for batch predictions.

> ⚠️ This project uses **synthetic data for learning purposes** and is not production-ready fraud software.
