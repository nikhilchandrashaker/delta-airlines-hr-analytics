# Synthetic Delta Air Lines HR Turnover Case Study Dataset

## Important
This is a fully synthetic educational dataset. It is not Delta Air Lines employee data, does not describe actual Delta policies or pay, and should not be used to make decisions about real employees.

## Files
- `employee_profiles.csv`: one row per synthetic employee.
- `monthly_employee_panel.csv`: one row per employee per observed month; operational, HR, compensation, engagement and outcome fields.
- `separation_events.csv`: terminal separation event table.
- `data_dictionary.csv`: field definitions and types.
- `dataset_summary.csv`: basic dataset QA and counts.

## Recommended modeling setup
Use `monthly_employee_panel.csv` to predict `voluntary_turnover_next_30d` from information available in the current month. Exclude rows where this target is null (right-censored final observation). Use `dataset_split` for employee-level train/validation/test partitions to prevent the same employee appearing in multiple splits.

Do not use `exit_type_this_month` or `voluntary_turnover` as predictors for the next-month target. They are contemporaneous outcomes and are included for descriptive analysis / event validation. Do not use `employee_id` as a model feature.

## Synthetic design
The data contains 2,500 synthetic employees across Flight Attendant, Ramp Agent and Gate Agent roles at six illustrative hubs (ATL, DTW, MSP, SLC, LAX, JFK), with monthly observations from January 2023 through December 2025. The simulation intentionally embeds plausible associations between junior tenure, reserve scheduling, commuting, operational disruption, fatigue indicators, pending transfers, engagement and voluntary attrition. These are designed signals, not empirical findings about Delta.

## Limitations
- No real Delta HR, scheduling, payroll, survey, or safety records were used.
- Hub-level and role-level values are illustrative.
- Replacement costs are assumptions for scenario analysis, not audited estimates.
- `pulse_survey_score` is quarterly and missing by design for non-survey months and nonrespondents.
- Monthly panel ends at a separation event; the final month of each employee's record may not have a subsequent month label.
