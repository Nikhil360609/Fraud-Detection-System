# Fraud Detection System for a Digital Payments Platform

## Objective
Score each payment for fraud risk and decide whether to **approve**, **review** or **block** it, using a threshold based on the cost of mistakes (missed fraud $200, review of a genuine payment $5).

## Dataset
`data/transactions_project.csv`: 20,060 simulated transactions (19,986 after cleaning), 331 of them fraud (1.66%). It contains no real payment data.

## Technologies
Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn (Logistic Regression, Random Forest, Gradient Boosting, Isolation Forest).

## The five tasks
1. Explore and clean the transactions.
2. Build the pipeline, split, and compare ways of handling class imbalance (with a leakage demonstration).
3. Compare ensembles using 5-fold stratified cross-validation.
4. Tune the Random Forest and choose a cost-based threshold.
5. Compare with Isolation Forest, inspect feature importances and score transactions.

## How to Run

### Run locally in VS Code
You need Python 3.11 or newer. Open the `Fraud-Detection-System` folder in VS Code. Install the Python extension, then open the integrated terminal.

1. Create and activate a virtual environment.

   Windows (PowerShell):
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
   macOS or Linux:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Install the dependencies.
   ```bash
   pip install -r requirements.txt
   ```
3. Run the project script from the project root.
   ```bash
   python fraud_detection_project.py
   ```

### What to expect
- A full run takes a few minutes, depending on your computer.
- The script prints `results_1` to `results_5`, evaluation metrics, threshold comparisons, feature importances and transaction scores.
- Keep the dataset at `data/transactions_project.csv`. If it is stored elsewhere, update the dataset path in the script.

## Evaluation metrics
Precision, recall, PR-AUC and ROC-AUC, plus total cost. Accuracy is reported but is misleading here: calling every payment genuine already scores 98.34%.

## Key findings
| Model (test set) | PR-AUC | ROC-AUC |
|---|---|---|
| Logistic Regression (plain) | 0.277 | 0.886 |
| Random Forest | 0.465 | 0.899 |
| Gradient Boosting | 0.433 | 0.885 |
| Tuned Random Forest | 0.496 | 0.901 |
| Isolation Forest | 0.066 | 0.784 |

- Moving the threshold from 0.5 to 0.28 cuts test cost from $7,745 to $6,875 and raises recall from 0.578 to 0.735, while precision falls from 0.244 to 0.110.
- The top features are `amount_ratio`, `amount_usd` and `hour`.
- Of 4,997 test payments, 4,441 are approved (22 frauds), 450 reviewed (18 frauds) and 106 blocked (43 frauds).

## Limitations
- The data is simulated, so results may not transfer to real payments.
- Test figures come from one random split, not a split by time.
- Most blocked payments are still genuine, and 22 of 83 test frauds are approved.
- Feature importances do not show what causes fraud.
- Probabilities are not calibrated.

---

# Written Answers and Results Guide

The following section contains the ten written answers for the five project tasks. The numerical `results_1` to `results_5` dictionaries are computed by `fraud_detection_project.py` when it runs; use the fresh terminal output as the final computed result.

### Task 1 — Explore and clean transactions

### Answer 1.5

The rule scores 0.9834 accuracy because only 331 of 19,986 payments are fraud, so calling everything genuine is right almost every time. It is useless because it catches none of those 331 frauds, and the frauds are exactly what the platform needs to find.


### Answer 1.6

An amount of zero or less and a negative account age cannot happen, so those 14 rows are data errors and any guessed replacement would be invented information. The median (for example 21.1 km for distance) is not pulled upwards by a few very large values as the mean would be, so it better represents a typical transaction.


### Task 2 — Pipeline, split and handling imbalance

### Answer 2.5

Class weights and oversampling raise Logistic Regression's recall from 0.120 to 0.795 and 0.783, but precision falls from 0.667 to about 0.08, so many more genuine payments are flagged. They do not make the model much better at ranking fraud above genuine payments: ROC-AUC stays near 0.887, and PR-AUC actually drops from 0.277 to about 0.185.


### Answer 2.6

The leakage test's PR-AUC of 0.986 is meaningless because oversampling before splitting puts copies of the same fraud rows in both training and test, so the model is tested on rows it has already seen. The correct order is to split first and then resample only the training set, leaving the test set at its real fraud rate.


### Task 3 — Ensembles and cross-validation

### Answer 3.5

PR-AUC concentrates on the rare fraud class through precision and recall, while ROC-AUC uses the false positive rate, which stays small-looking because genuine payments are so numerous. For Logistic Regression, ROC-AUC barely moves across the plain, balanced and oversampled versions (0.886, 0.888, 0.887), but PR-AUC shows a clear difference (0.277 against 0.184 and 0.186).


### Answer 3.6

With only 248 training frauds, one split can be lucky or unlucky; five stratified folds keep the fraud share similar in each and give five estimates. The standard deviation shows how much the score depends on the split: Random Forest has the highest mean (0.456, std 0.043), but its lead over Gradient Boosting (0.435, std 0.065) is smaller than that spread, so it is not a decisive win.


### Task 4 — Tune the model and choose the threshold from cost

### Answer 4.5

A missed fraud costs \$200 but a needless review only \$5, so the best threshold is the one that minimises total money lost, not the default 0.5. It is chosen from out-of-fold training predictions so that each row is scored by a model that never saw it, while the test set stays untouched and can still give an honest final estimate.


### Answer 4.6

Lowering the threshold from 0.5 to 0.28 raised recall from 0.578 to 0.735 (frauds caught rose from 48 to 61) and lowered precision from 0.244 to 0.110 (genuine payments flagged rose from 149 to 495). Total test cost still fell from \$7,745 to \$6,875, a saving of \$870, because the 13 extra frauds caught are worth more than the 346 extra reviews.


### Task 5 — Isolation Forest, importance and the scoring system

### Answer 5.5

The model relies most on amount_ratio (0.260), amount_usd (0.162) and hour (0.091), and the engineered amount_ratio ranking first suggests that how unusual a payment is for that account says more than its size alone. This is not proof of cause: importances only show what the forest used to split simulated data, they give no direction of effect, they can favour columns with many distinct values, and related columns such as the two amount features share credit.


### Answer 5.6

Isolation Forest, which never sees the labels, reaches PR-AUC 0.066 and ROC-AUC 0.784, far below the tuned Random Forest's 0.496 and 0.901, so the supervised model should drive decisions. First, work the review queue from highest risk down, since REVIEW holds 450 test payments with only 18 frauds (4.0%). Second, give blocked customers a quick way to verify themselves, since only 43 of 106 blocked payments were fraud, and audit a sample of approvals because 22 of 83 test frauds were still approved. One honest limit is that the data is simulated and from a single random split, so these figures may not hold on real or future payments.

## Where to find the computed results

Run the main script from the project root:

```bash
python fraud_detection_project.py
```

The script calculates and prints `results_1`, `results_2`, `results_3`, `results_4`, and `results_5`, along with evaluation metrics, threshold comparisons, feature importances, and transaction scores. Do not replace these computed results with manually typed values.
