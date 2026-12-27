# 🔍 Fraud Detection System for Digital Payments

A Machine Learning Project for Detecting Fraudulent Transactions

---

## 📌 1. Project Overview

This project develops a machine learning-based fraud detection system for a digital payments platform.

The system analyses transaction data, identifies suspicious patterns, compares multiple machine learning models, and assigns a risk-based decision to each transaction.

The three possible decisions are:

- **APPROVE:** Allow the transaction.
- **REVIEW:** Send the transaction for manual verification.
- **BLOCK:** Block the transaction.

The project also uses financial cost analysis to select a suitable fraud detection threshold.

---

## 📊 2. Dataset Information

- **Dataset:** `transactions_project.csv`
- **Dataset Location:** `data/transactions_project.csv`

| Description | Count |
|---|---:|
| Original transactions | 20,060 |
| Duplicate rows removed | 60 |
| Impossible rows removed | 14 |
| Final cleaned transactions | 19,986 |
| Fraudulent transactions | 331 |

**Fraud Rate:** 1.66%

The dataset contains simulated digital payment transactions and is used for educational and machine learning purposes.

---

## 🛠️ 3. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

**Development Environment:** Visual Studio Code

---

## 📁 4. Project Structure

```text
Fraud-Detection-System/
│
├── data/
│   └── transactions_project.csv
│
├── fraud_detection_project.py
├── README.md
└── requirements.txt
```

---

## 🎯 5. Project Tasks

### Task 1 — Data Exploration and Cleaning

- Explore the transaction dataset.
- Identify missing values and duplicate records.
- Remove impossible transaction records.
- Perform exploratory data analysis.
- Create useful features.

### Task 2 — Classification Pipeline

- Build a preprocessing and classification pipeline.
- Perform train-test splitting.
- Handle class imbalance.
- Compare class weighting and oversampling.
- Demonstrate data leakage.

### Task 3 — Model Comparison

Compare the following classification models:

- Logistic Regression
- Random Forest
- Gradient Boosting

Use 5-fold Stratified Cross-Validation for model evaluation.

### Task 4 — Hyperparameter Tuning and Threshold Selection

- Apply GridSearchCV.
- Tune Random Forest parameters.
- Compare decision thresholds.
- Select a threshold using financial cost analysis.

### Task 5 — Anomaly Detection and Transaction Scoring

- Apply Isolation Forest.
- Compare supervised and unsupervised approaches.
- Analyse feature importance.
- Build a transaction scoring function.
- Assign APPROVE, REVIEW and BLOCK decisions.

---

## 💻 6. Installation and Setup

### Step 1 — Clone the Repository

Open PowerShell or the VS Code terminal.

Copy and run:

```powershell
git clone https://github.com/Nikhil360609/Fraud-Detection-System.git
```

### Step 2 — Open the Project Folder

```powershell
cd Fraud-Detection-System
```

Open this folder in Visual Studio Code.

### Step 3 — Create a Virtual Environment

```powershell
python -m venv .venv
```

### Step 4 — Activate the Virtual Environment

```powershell
.venv\Scripts\Activate.ps1
```

### Step 5 — Install Required Libraries

```powershell
pip install -r requirements.txt
```

### Step 6 — Run the Project

```powershell
python fraud_detection_project.py
```

**Important:** Keep the dataset inside the `data` folder. The Python script automatically searches for the dataset at the expected project location.

---

## 📈 7. Model Performance

The following results were obtained during project execution.

### Classification Model Comparison

| Model | PR-AUC | ROC-AUC |
|---|---:|---:|
| Logistic Regression (Plain) | 0.277 | 0.886 |
| Random Forest | 0.465 | 0.899 |
| Gradient Boosting | 0.433 | 0.885 |
| Tuned Random Forest | 0.496 | 0.901 |
| Isolation Forest | 0.066 | 0.784 |

**Best Performing Model:** Tuned Random Forest

### Evaluation Metrics

The project uses:

- Accuracy
- Precision
- Recall
- PR-AUC
- ROC-AUC
- Financial Cost

PR-AUC is particularly useful because the dataset contains significantly fewer fraudulent transactions than genuine transactions.

---

## 💰 8. Cost-Based Threshold Selection

The project selects a decision threshold by considering the financial cost of missed fraud and unnecessary reviews.

**Selected Threshold:** 0.28

| Metric | Threshold 0.50 | Threshold 0.28 |
|---|---:|---:|
| Total Test Cost | $7,745 | $6,875 |
| Recall | 0.578 | 0.735 |
| Precision | 0.244 | 0.110 |

**Result:** The selected threshold reduced the total test cost by $870.

### Transaction Decision Summary

Total test transactions: 4,997

| Decision | Transactions | Fraudulent |
|---|---:|---:|
| APPROVE | 4,441 | 22 |
| REVIEW | 450 | 18 |
| BLOCK | 106 | 43 |

---

## ⚠️ 9. Project Limitations

- The dataset is simulated and may not represent actual financial transactions.
- The evaluation uses a random train-test split rather than a time-based split.
- Some fraudulent transactions may still be approved.
- Some genuine transactions may be incorrectly blocked or reviewed.
- Feature importance does not establish causation.
- Predicted probabilities are not calibrated.

---

## 📝 10. Written Answers

This section contains the written answers for all five project tasks.

### Task 1 — Explore and Clean Transactions

**Answer 1.5**

The rule scores 0.9834 accuracy because only 331 of 19,986 payments are fraud, so calling everything genuine is right almost every time. It is useless because it catches none of those 331 frauds, and the frauds are exactly what the platform needs to find.

**Answer 1.6**

An amount of zero or less and a negative account age cannot happen, so those 14 rows are data errors and any guessed replacement would be invented information. The median (for example 21.1 km for distance) is not pulled upwards by a few very large values as the mean would be, so it better represents a typical transaction.

### Task 2 — Pipeline, Split and Handling Imbalance

**Answer 2.5**

Class weights and oversampling raise Logistic Regression's recall from 0.120 to 0.795 and 0.783, but precision falls from 0.667 to about 0.08, so many more genuine payments are flagged. They do not make the model much better at ranking fraud above genuine payments: ROC-AUC stays near 0.887, and PR-AUC actually drops from 0.277 to about 0.185.

**Answer 2.6**

The leakage test's PR-AUC of 0.986 is meaningless because oversampling before splitting puts copies of the same fraud rows in both training and test, so the model is tested on rows it has already seen. The correct order is to split first and then resample only the training set, leaving the test set at its real fraud rate.

### Task 3 — Ensembles and Cross-Validation

**Answer 3.5**

PR-AUC concentrates on the rare fraud class through precision and recall, while ROC-AUC uses the false positive rate, which stays small-looking because genuine payments are so numerous. For Logistic Regression, ROC-AUC barely moves across the plain, balanced and oversampled versions (0.886, 0.888, 0.887), but PR-AUC shows a clear difference (0.277 against 0.184 and 0.186).

**Answer 3.6**

With only 248 training frauds, one split can be lucky or unlucky; five stratified folds keep the fraud share similar in each and give five estimates. The standard deviation shows how much the score depends on the split: Random Forest has the highest mean (0.456, std 0.043), but its lead over Gradient Boosting (0.435, std 0.065) is smaller than that spread, so it is not a decisive win.

### Task 4 — Model Tuning and Cost-Based Threshold

**Answer 4.5**

A missed fraud costs $200 but a needless review only $5, so the best threshold is the one that minimises total money lost, not the default 0.5. It is chosen from out-of-fold training predictions so that each row is scored by a model that never saw it, while the test set stays untouched and can still give an honest final estimate.

**Answer 4.6**

Lowering the threshold from 0.5 to 0.28 raised recall from 0.578 to 0.735 (frauds caught rose from 48 to 61) and lowered precision from 0.244 to 0.110 (genuine payments flagged rose from 149 to 495). Total test cost still fell from $7,745 to $6,875, a saving of $870, because the 13 extra frauds caught are worth more than the 346 extra reviews.

### Task 5 — Isolation Forest, Feature Importance and Scoring

**Answer 5.5**

The model relies most on amount_ratio (0.260), amount_usd (0.162) and hour (0.091), and the engineered amount_ratio ranking first suggests that how unusual a payment is for that account says more than its size alone. This is not proof of cause: importances only show what the forest used to split simulated data, they give no direction of effect, they can favour columns with many distinct values, and related columns such as the two amount features share credit.

**Answer 5.6**

Isolation Forest, which never sees the labels, reaches PR-AUC 0.066 and ROC-AUC 0.784, far below the tuned Random Forest's 0.496 and 0.901, so the supervised model should drive decisions. First, work the review queue from highest risk down, since REVIEW holds 450 test payments with only 18 frauds (4.0%). Second, give blocked customers a quick way to verify themselves, since only 43 of 106 blocked payments were fraud, and audit a sample of approvals because 22 of 83 test frauds were still approved. One honest limit is that the data is simulated and from a single random split, so these figures may not hold on real or future payments.

---

## ▶️ 11. Reproducing the Results

To reproduce the project results, run:

```powershell
python fraud_detection_project.py
```

The script calculates and prints the results for all five tasks, including:

- Data cleaning statistics
- Model evaluation metrics
- Cross-validation scores
- Hyperparameter tuning results
- Threshold comparisons
- Feature importance
- Transaction risk scores

**Note:** The numerical results shown in this README are from the recorded project execution. Running the script may produce different results if the dataset, random seed, or software environment changes.

---

## 👨‍💻 Project Repository

**GitHub:** https://github.com/Nikhil360609/Fraud-Detection-System

**Project Type:** Machine Learning / Data Science

**Language:** Python