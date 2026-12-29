# Bank Fraud Detection on PaySim

Machine-learning pipeline that flags fraudulent mobile-money transactions before they complete, built as a data-science interview case study.

## Result
Test period, threshold chosen on a separate validation set:

| Metric | Value |
|---|---|
| Recall | 77.7% (1,243 of 1,600 frauds caught) |
| Precision | 26.5% (3,455 false alerts) |
| Test PR-AUC | 0.631 |
| Existing rule (isFlaggedFraud) | recall about 0.2%, precision 100% |

## What makes this different from the usual tutorial solution
1. **Leakage removed.** The dataset authors say fraudulent transactions are cancelled, so post-transaction balances reflect the outcome. The destination balance is unchanged in 50% of frauds vs 0.06% of legitimate transactions. I dropped these columns.
2. **Time-based split** (train: steps 1-500, validation: 501-600, test: 601+) instead of a random split.
3. **Threshold chosen on validation**, not on the test set.
4. **Only TRANSFER and CASH_OUT are modelled**, since all fraud occurs there.
5. **Honest caveats:** the data is synthetic, the test period has a high fraud share (3.7%), so precision is optimistic. Some patterns (hour of day, zero balances) may be simulator artifacts.

## Method
Features: transaction type, log amount, hour of day and an "account drained" flag. Model: gradient boosting with balanced class weights; compared with logistic regression and random forest. Feature importance via permutation importance. The notebook also answers the eight business questions of the case.

## Run it
1. Download the PaySim dataset from Kaggle (ealaxi/paysim1) and save it as `data/data.csv`.
2. `pip install -r requirements.txt`
3. Open `fraud.ipynb` and run all cells (loading the data takes about a minute).

## Credits
Structure inspired by the "Bank Fraud Prediction" tutorial by SouvikChai; the modelling choices listed above are my own changes.
