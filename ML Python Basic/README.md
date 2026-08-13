# Employee Performance ML Project

This project analyzes employee factors and builds a simple machine-learning model to predict performance.

## Dataset
The included CSV is synthetic because no original dataset was attached. Replace:
`data/employee_performance.csv`
with the real dataset and keep these column names:

- WorkingHours
- TrainingHours
- ExperienceYears
- PerformanceScore

## Install
```bash
pip install -r requirements.txt
```

## Run
```bash
python src/employee_performance_analysis.py
```

## Outputs
The script creates:
- descriptive statistics
- correlation matrix
- regression coefficients
- MAE, RMSE, R²
- performance distribution chart
- three feature-vs-performance charts
- actual-vs-predicted chart

## Note
The included results are demonstrations using synthetic data and should not be used for real HR decisions.
