# Loan Default Risk Prediction

A machine learning app that estimates whether a loan applicant is likely to default.

**Live app:** add your Streamlit link here

## Data
`Loan_default.csv` (add its source here): 255,347 applications, 18 columns. Target: `Default` (1 = defaulted, about 11.6%).

## Procedure
1. **Cleaning:** checked for duplicates and missing values (none missing). `LoanID` was dropped as it carries no information. The pipeline still imputes median / most frequent values for incomplete future inputs.
2. **Exploration:** class balance, box plots and a correlation heatmap (see `reports/`).
3. **Feature engineering:** `LoanToIncome` and `PaymentToIncome` (monthly repayment over monthly income).
4. **Preprocessing:** numbers standardised, categories one-hot encoded, fitted on training data only to avoid leakage.
5. **Split:** 60% training, 20% validation, 20% test, stratified.
6. **Models:** Logistic Regression, Decision Tree, Random Forest, with balanced class weights.
7. **Selection:** highest validation ROC AUC.

## Test results
| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.691 | 0.227 | 0.694 | 0.343 | 0.761 |
| Decision Tree | 0.674 | 0.212 | 0.663 | 0.321 | 0.727 |
| Random Forest | 0.710 | 0.233 | 0.651 | 0.343 | 0.751 |

Logistic Regression was selected. Confusion matrices are in `reports/`.

## Why accuracy is not the main metric
Predicting "no default" for everyone would score about 88% accuracy while catching no defaulters. Balanced weights trade accuracy for recall.

## Limitations
Precision is low: most applicants flagged as risky did not default. Features such as age and marital status raise fairness concerns. Not suitable for real lending decisions.

## Run it
```
pip install -r requirements.txt
python train.py
streamlit run app.py
```
https://loan-default-predictor-mbvpecpm2opkqb6h3jrtww.streamlit.app/
