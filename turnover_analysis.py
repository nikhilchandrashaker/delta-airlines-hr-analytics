"""Turnover analysis on the synthetic (not real Delta) HR dataset.
Run from the folder holding the CSVs: python turnover_analysis.py"""
import numpy as np, pandas as pd, shap, xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SUFFIX = "_1"  # set to "" if your files have no suffix
p = pd.read_csv(f"monthly_employee_panel{SUFFIX}.csv", parse_dates=["month"])
pr = pd.read_csv(f"employee_profiles{SUFFIX}.csv", parse_dates=["hire_date"])
p = p.sort_values(["employee_id", "month"]).reset_index(drop=True)

# 1. Data quality
assert not p.duplicated(["employee_id", "month"]).any()
assert (p.month >= p.employee_id.map(pr.set_index("employee_id").hire_date)).all()
p["pulse_last"] = p.groupby("employee_id").pulse_survey_score.ffill()
d = p[p.voluntary_turnover_next_30d.notna()].copy()
d["y"] = d.voluntary_turnover_next_30d.astype(int)
ann = lambda m: 1 - (1 - m) ** 12
print("labeled rows", len(d), "exits", d.y.sum(), "monthly", d.y.mean(), "annualized", ann(d.y.mean()))

# 2. Rates by group
d["tenure"] = pd.cut(d.seniority_months, [-1, 5, 11, 23, 59, 9999], labels=["0-5", "6-11", "12-23", "24-59", "60+"])
d["new"] = (d.seniority_months < 6).astype(int)
d["reserve"] = (d.schedule_type == "Reserve").astype(int)
d["reserve_commuter"] = d.reserve * d.is_commuter
for k in ["tenure", "role_type", "assigned_hub", "schedule_type", "is_commuter", "reserve_commuter", "transfer_request_pending"]:
    t = d.groupby(k, observed=True).y.agg(["mean", "sum", "size"])
    print(t.assign(annualized=ann(t["mean"])).round(4), "\n")

# 3. Significance: rate ratios, bootstrap resampling whole employees
rng = np.random.default_rng(0)
_, code = np.unique(d.employee_id, return_inverse=True)
def ratio_ci(mask, ref=None, n=2000):
    ref = ~mask if ref is None else ref
    cols = [np.bincount(code, weights=w) for w in (d.y * mask, mask * 1, d.y * ref, ref * 1)]
    s = np.column_stack(cols)
    boot = [s[rng.integers(0, len(s), len(s))].sum(0) for _ in range(n)]
    r = [(a / b) / (c / e) for a, b, c, e in boot]
    return (d.y[mask].mean() / d.y[ref].mean(), *np.percentile(r, [2.5, 97.5]))
tests = {"first 6 months": (d.new == 1,), "transfer pending": (d.transfer_request_pending == 1,),
         "reserve": (d.reserve == 1,), "commuter": (d.is_commuter == 1,), "reserve commuter": (d.reserve_commuter == 1,)}
tests |= {f"role {r} vs rest": (d.role_type == r,) for r in d.role_type.unique()}
tests |= {f"hub {h} vs rest": (d.assigned_hub == h,) for h in d.assigned_hub.unique()}
for name, args in tests.items():
    print("%-30s ratio %.2f  95%% CI %.2f-%.2f" % (name, *ratio_ci(*args)))

# 4. Replacement cost and break-even
v = p[p.voluntary_turnover == 1]
print("\ncost all exits", v.estimated_replacement_cost_usd.sum())
print(v.groupby(v.month.dt.year).estimated_replacement_cost_usd.agg(["size", "sum"]))
new, rest = d[d.new == 1], d[d.new == 0]
excess = new.y.sum() - len(new) * rest.y.mean()
cost = new[new.y == 1].estimated_replacement_cost_usd.mean()
hires = (pr.hire_date >= "2023-01-01").sum()
print("new exits", new.y.sum(), "excess", excess, "avg cost", cost, "window hires", hires, "new rows", len(new))

# 5. Models
num = ["seniority_months", "base_hourly_rate_usd", "scheduled_credit_hours", "irrops_delay_hours",
       "red_eye_or_overnight_count", "last_minute_reroutes", "sick_calls_last_90d", "overtime_pay_usd",
       "per_diem_pay_usd", "transfer_request_pending", "supervisor_span_of_control", "is_commuter",
       "pulse_last", "reserve", "new"]
X = d[num].join(pd.get_dummies(d[["role_type", "assigned_hub"]])).astype(float)
tr, va, te = [d.dataset_split == s for s in ("train", "validation", "test")]
X["pulse_last"] = X.pulse_last.fillna(X.pulse_last[tr].median())
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X[tr], d.y[tr])
xg = xgb.XGBClassifier(n_estimators=1000, max_depth=2, learning_rate=0.02, min_child_weight=20, subsample=0.8,
                       eval_metric="logloss", early_stopping_rounds=50, random_state=0)
xg.fit(X[tr], d.y[tr], eval_set=[(X[va], d.y[va])], verbose=False)
for name, m in [("logistic", lr), ("xgboost", xg)]:
    for split, mk in [("validation", va), ("test", te)]:
        q, y = m.predict_proba(X[mk])[:, 1], d.y[mk]
        top = q >= np.quantile(q, 0.9)
        print(name, split, "auc", roc_auc_score(y, q), "top10 rate", y[top].mean(), "base", y.mean(), "recall", y[top].sum() / y.sum())

# 6. SHAP (XGBoost, test set)
sv = shap.TreeExplainer(xg).shap_values(X[te])
imp = pd.Series(np.abs(sv).mean(0), index=X.columns).sort_values(ascending=False)
print("\nSHAP share\n", (imp / imp.sum()).head(8).round(3))

# 7. Scenarios: close part of the new-hire vs. experienced gap (assumed, not estimated, effects)
for share in (0.10, 0.25, 0.50):
    avoided = excess * share
    print(f"close {share:.0%}: exits avoided {avoided:.0f}, saved ${avoided * cost:,.0f}, "
          f"per year ${avoided * cost / 3:,.0f}, break-even per new-hire month ${avoided * cost / len(new):,.0f}")

# Sensitivity: count exits in the month they happen, so hire-month exits are included
p["new"] = p.seniority_months < 6
p["first_year"] = p.seniority_months < 12
for col in ["new", "first_year"]:
    a, b = p[p[col]], p[~p[col]]
    extra = a.voluntary_turnover.sum() - len(a) * b.voluntary_turnover.mean()
    avg = a[a.voluntary_turnover == 1].estimated_replacement_cost_usd.mean()
    print("SENS", col, "exits", a.voluntary_turnover.sum(), "rate", a.voluntary_turnover.mean(), "vs", b.voluntary_turnover.mean(),
          "excess", extra, "excess cost", extra * avg)
