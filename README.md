# Improving first-year retention: an airline turnover case study

**All data is synthetic.** It is not Delta Air Lines data, does not describe Delta policies or pay, and must not be used for decisions about real employees.

## Question
How much could an airline reduce turnover and replacement costs by improving first-year retention?

## Headline results
- Voluntary turnover: 3.3% per month (about 33% annualized); 1,575 exits, $30.0M in assumed replacement cost.
- First-year monthly quit rate: 5.7%, against 3.0% for longer-tenured staff. The excess is about $3.2M over 2023-2025.
- Models reach only about 0.60 test AUC, so results are for groups, not individuals.

## Files
- `turnover_analysis.py`: data checks, rates, bootstrap intervals, cost scenarios, logistic regression, XGBoost, SHAP.
- `turnover_dashboard.html`: interactive summary; open it in a browser.
- Research paper: add your exported copy of the doc.

## Run
Put the dataset CSVs beside the script. It expects names ending in `_1` (set `SUFFIX = ""` otherwise).

    pip install numpy pandas scikit-learn xgboost shap
    python turnover_analysis.py

## Limitations
Associations were designed into the simulation. There is no performance rating or layover-rest variable, and replacement costs are assumptions.
