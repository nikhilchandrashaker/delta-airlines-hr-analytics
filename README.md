# Synthetic Delta Air Lines HR Turnover Case Study Dataset

## Important disclosure
This is entirely synthetic educational data. It is not Delta Air Lines employee data, does not describe actual Delta policies or pay, and must not be used to make decisions about real employees.

## Files
- `employee_profiles.csv`: one row per synthetic employee.
- `monthly_employee_panel.csv`: one row per employee per observed month.
- `separation_events.csv`: terminal separation event table.
- `data_dictionary.csv`: field definitions and types.
- `dataset_summary.csv`: recalculated dataset statistics.
- `data_quality_audit.csv`: validation checks for common data-integrity issues.

## Corrected data-integrity rule
The monthly panel begins no earlier than each employee's hire month. There are zero pre-hire employee-month records. Employees hired after the observation window begins enter the panel in their hire month. Seniority is calculated from the hire date and is nonnegative.

## Modeling
Use `voluntary_turnover_next_30d` as the primary prediction target, using only information available in the current month. Exclude rows where this target is null (the employee has no subsequent observed month). Do not use `exit_type_this_month` or `voluntary_turnover` as predictors for the next-month target. Do not use `employee_id` as a model feature. Use `dataset_split` for employee-level train/validation/test partitions.

## Synthetic design
The dataset includes 2,500 synthetic employees across Flight Attendant, Ramp Agent and Gate Agent roles at six illustrative hubs (ATL, DTW, MSP, SLC, LAX, JFK), with monthly observations from January 2023 through December 2025. The simulation embeds designed associations between tenure, reserve scheduling, commuting, operational disruption, fatigue indicators, pending transfers, engagement and voluntary attrition. These are simulated patterns, not empirical findings about Delta.

## Limitations
- No real Delta HR, scheduling, payroll, survey, or safety records were used.
- Hub-level and role-level values are illustrative.
- Replacement costs are assumptions, not audited estimates.
- `pulse_survey_score` is quarterly and missing by design for non-survey months and nonrespondents.
- Employees leave the monthly panel after a terminal separation event; final employee-months are right-censored for next-month prediction.
- No employee performance rating or layover-rest variable is included, so the dataset cannot test high-performer attrition or layover-rest effects.
