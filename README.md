# Real-Time Credit Card Fraud Detection ML System

A production-ready, portfolio-quality machine learning system built to detect fraudulent credit card transactions on a highly imbalanced dataset. This system demonstrates rigorous machine learning methodologies, handles extreme class imbalance (0.17%), optimizes operating decision boundaries using custom cost functions, provides interpretability via SHAP, and serves real-time predictions through a containerized FastAPI app.

---

## 🚀 Key Performance Results (Test Set)

Our final champion model is a **Tuned XGBoost Classifier** evaluated on the untouched, scaled test set (20% split) at the optimal cost-minimizing decision threshold:

- **Precision-Recall AUC (PR-AUC / Average Precision):** `0.8724`
- **Optimal Decision Threshold:** `0.5200` (derived via cost-minimization)
- **Precision:** `71.07%` (minimizes customer verification friction)
- **Recall:** `87.76%` (detects 86 out of 98 fraud cases)
- **F1-Score:** `0.7854`

*(Rerun 2026-08-15: `notebooks/03_model_experiments.ipynb`'s pipeline replicated as a script — full CV comparison, Optuna tuning, final retrain, and test-set evaluation — after seeding Optuna's `TPESampler` in `src/models/tune.py`, which previously had no fixed seed. Two independent full reruns produced bit-for-bit identical results, confirming these numbers are now stable.)*

### Confusion Matrix (Test Split of 56,962 transactions):
| Actual \ Predicted | Predicted Legitimate (0) | Predicted Fraudulent (1) |
| :--- | :---: | :---: |
| **Actual Legitimate (Class 0)** | 56,829 (True Negatives) | 35 (False Positives) |
| **Actual Fraudulent (Class 1)** | 12 (False Negatives) | 86 (True Positives) |

![PR Curve](docs/images/pr_curve.png)
![SHAP Summary](docs/images/shap_summary.png)

---

## 📊 Problem Statement & Dataset Description

Credit card fraud is a classic example of an extreme class imbalance problem. We use the Kaggle **[mlg-ulb creditcard fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)** dataset, consisting of credit card transactions made by European cardholders in September 2013:

- **Total Transactions:** 284,807
- **Legitimate Transactions:** 284,315 (99.83%)
- **Fraudulent Transactions:** 492 (0.17%)
- **Class Imbalance Ratio:** **~578:1** (only 0.17% of transactions are fraud)
- **Features:** 30 features including `Time` (seconds elapsed since first transaction), `Amount` (transaction amount), and 28 PCA-transformed numerical components (`V1` to `V28`) due to privacy constraints.

### Why Accuracy is Misleading
In highly imbalanced contexts, accuracy is a deceptive metric. A naive classifier that predicts "Legitimate" (Class 0) for all transactions achieves an accuracy of **99.8273%** but detects 0% of frauds.

Similarly, **ROC-AUC** can be misleadingly optimistic because it includes True Negatives ($TN$) in its False Positive Rate calculation ($FPR = \frac{FP}{FP+TN}$). Since $TN$ is massive (~284,000), the $FPR$ stays artificially low even if the model makes hundreds of false positive mistakes.

**PR-AUC (Average Precision)** focuses entirely on the minority class by plotting Precision against Recall, making it the most mathematically rigorous evaluation metric for fraud detection.

---

## 🔍 Critical Methodology

### 1. Train/Test Split BEFORE Resampling (No Leakage)
A common mistake in imbalanced learning is applying oversampling (like SMOTE) to the entire dataset before splitting. Doing so leaks information because synthetic samples in the test split are created based on neighbor points that end up in the training split.
- **Our Approach:** We perform a **Stratified 80/20 train/test split first**.
- **SMOTE** is applied **only** to the training folds during cross-validation and final training. The test split remains completely untouched, containing only real transactions.

### 2. Stratified K-Fold Cross-Validation
With a positive class rate of 0.17%, random K-Fold splits could leave validation folds with zero or near-zero fraud cases. We utilize **Stratified K-Fold CV (5 Folds)**, ensuring every fold maintains the exact 0.17% positive class ratio for stable training and evaluation.

### 3. Cost-Based Decision Boundary Search
Standard ML models output probabilities and apply a default threshold of $0.5$. However, in fraud detection, costs are highly asymmetric:
- **False Negative (Missed Fraud):** Costly (e.g., Bank absorbs the loss, say $Cost_{FN} = 10$).
- **False Positive (Legitimate Blocked):** Moderately costly (e.g., Customer friction/verification, say $Cost_{FP} = 1$).

We sweep probability thresholds from $0.01$ to $0.99$ to minimize:
$$\text{Total Operational Cost} = (FN \times Cost_{FN}) + (FP \times Cost_{FP})$$

At the default threshold ($t=0.5$), the model produced **38 False Positives and 12 False Negatives**. Our sweep identified **$t = 0.52$** as the optimal threshold, reducing False Positives to 35 while maintaining a Recall of $87.76\%$ — lowering operational cost and customer friction.

---

## 📈 Model Comparison Results (5-Fold CV)

We trained and compared 4 models on the training set using Stratified 5-Fold CV:

| Model | CV PR-AUC | CV Precision (t=0.5) | CV Recall (t=0.5) | CV F1-Score (t=0.5) |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression (SMOTE)** | 0.7712 | 0.0600 | **0.9188** | 0.1126 |
| **Random Forest (SMOTE)** | 0.7907 | **0.4588** | 0.8248 | **0.5857** |
| **Tuned XGBoost (SMOTE) 🏆** | **0.8269** | 0.2833 | 0.8706 | 0.4256 |
| **Isolation Forest (Unsupervised)** | 0.1333 | 0.2308 | 0.2286 | 0.2297 |

*Note: Isolation Forest was trained in an unsupervised manner on normal transactions only. The low PR-AUC (0.1333) demonstrates that treating fraud as unsupervised anomaly detection underperforms significantly compared to supervised classification when labeled data is available.*

---

## 🧠 SHAP Interpretability Findings

To satisfy compliance and risk audit requirements, we explain the XGBoost model predictions using SHAP (SHapley Additive exPlanations):

- **Top Global Drivers:** The PCA features **`V17`**, **`V14`**, **`V12`**, and **`V10`** are the strongest drivers of fraud classification.
- **Directional Impact:** Extremely low negative values in these components strongly drive the model's output towards a positive classification (Fraud).
- **Local Explanations:** The notebook `04_shap_interpretability.ipynb` shows individual transaction explanations (e.g., waterfall plots) revealing exactly which specific transaction characteristics triggered the fraud flag.

---

## ⚠️ Limitations & Future Work

This system is portfolio/demonstration-grade, not a deployed production service. Known limitations:

- **No domain feature engineering.** `V1`–`V28` are PCA-anonymized for privacy, so merchant-, device-, or behavior-based features (e.g., "time since last transaction at this merchant") can't be constructed from this dataset.
- **Static snapshot, no concept drift handling.** The data covers a fixed window in September 2013. A real deployment would need drift detection and a scheduled retraining pipeline, since fraud patterns evolve.
- **Cost assumptions are illustrative.** The 10:1 FN:FP cost ratio was chosen for demonstration; a real deployment would calibrate this against actual historical loss and friction data from the business.
- **No prediction monitoring.** The API logs predictions to `logs/predictions.log`, but there's no drift/alerting layer watching the live prediction distribution over time.
- **Single-model serving.** No A/B testing, shadow deployment, or champion/challenger setup — the API always serves the one saved artifact.

---

## 🛠️ How to Run

### Workspace Structure
```
fraud-detection-ml/
├── config/config.yaml
├── data/
│   ├── raw/                 # Contains creditcard.csv (downloaded automatically)
│   └── processed/           # Contains stratified scaled splits
├── notebooks/               # Run end-to-end notebooks 01-04
├── src/                     # Core python modules
├── models/artifacts/        # Best model + RobustScaler artifacts, SHAP plots
├── tests/                   # Pytest suite
└── docker/                  # Container files
```

### 1. Local Python Setup
Tested with **Python 3.11**. Ensure you have `uv` installed (Astral's fast environment manager):
```bash
# Create a Python 3.11 virtual environment
uv venv --python 3.11
source .venv/bin/activate

# Install package dependencies
uv pip install -r requirements.txt

# Run the ingestion & preprocessing script (downloads & scales data)
uv run python -m src.data.preprocess

# Run unit and integration tests
PYTHONPATH=. uv run pytest tests/
```

### 2. Running Jupyter Notebooks
Start the Jupyter environment to run notebooks `01_eda.ipynb` through `04_shap_interpretability.ipynb`:
```bash
uv run jupyter notebook
```

### 3. Docker Deployment
You can build and deploy the real-time inference API inside a Docker container:
```bash
# Start the FastAPI service on port 8000
docker-compose -f docker/docker-compose.yml up --build -d

# Verify container is running and healthy
curl http://localhost:8000/health
```

### 4. Sending a Real-time Inference Request
You can query the `/predict` endpoint using `curl` with a transaction payload:
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "Time": 406.0, "V1": -2.31, "V2": 1.95, "V3": -1.61, "V4": 4.00,
       "V5": -0.52, "V6": -1.43, "V7": -2.54, "V8": 1.39, "V9": -2.77,
       "V10": -2.77, "V11": 3.20, "V12": -2.90, "V13": -0.60, "V14": -4.29,
       "V15": 0.39, "V16": -1.14, "V17": -2.83, "V18": -0.02, "V19": 0.42,
       "V20": 0.13, "V21": 0.52, "V22": -0.04, "V23": -0.47, "V24": 0.32,
       "V25": 0.04, "V26": 0.18, "V27": 0.26, "V28": -0.14, "Amount": 239.93
     }'
```

Response format:
```json
{
  "fraud_probability": 0.985231,
  "is_fraud": true,
  "threshold_used": 0.51
}
```
All prediction scores are logged automatically to `logs/predictions.log` for auditable model tracking.

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
