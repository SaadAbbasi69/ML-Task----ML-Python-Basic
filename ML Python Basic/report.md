# Employee Performance Analysis and Machine Learning

## 1. Objective
The objective is to analyze employee information before building a machine-learning model that predicts the employee performance score and identifies the factors associated with performance.

The available variables are:
- Working hours
- Training hours
- Experience
- Performance score

## 2. Dataset
No original dataset was attached to the request. Therefore, this project includes a **synthetic example dataset** named `employee_performance.csv` with 120 employee records. It is provided only to demonstrate the complete analysis workflow. Replace it with the company's real HR dataset before using the results for business decisions.

## 3. Data Preparation
The dataset was checked for:
- Missing values
- Duplicate rows
- Data types
- Basic descriptive statistics
- Reasonable numeric ranges

The analysis uses the three input variables as predictors:
`WorkingHours`, `TrainingHours`, and `ExperienceYears`.

The target variable is:
`PerformanceScore`.

## 4. Exploratory Data Analysis
Descriptive statistics and a correlation matrix are provided in the `outputs` folder.

The scatter plots show the relationship between each employee factor and performance. The performance distribution shows how scores are spread across employees.

## 5. Correlation Analysis
Correlation values are calculated using Pearson correlation. Correlation indicates association, not causation.

The strongest simple relationship in this example is:
**ExperienceYears**
with correlation:
**0.537**

## 6. Machine Learning Model
A Linear Regression model was trained using:
- WorkingHours
- TrainingHours
- ExperienceYears

The dataset was divided into:
- 80% training data
- 20% testing data

Random state: 42.

### Model performance
- MAE: **4.382**
- RMSE: **5.340**
- R²: **0.645**

Lower MAE/RMSE indicate smaller prediction errors. R² indicates the proportion of variation explained by the model.

## 7. Feature Importance / Coefficients
For linear regression, coefficients describe the expected change in performance for a one-unit increase in a feature while the other features are held constant.

The strongest coefficient by absolute size in this example is:
**ExperienceYears (positive effect, coefficient = 0.8849)**

See `outputs/model_coefficients.csv` for all coefficients.

## 8. Business Interpretation
Based on this demonstration dataset:
1. Training hours are associated with employee performance and can be investigated as an area for employee development.
2. Experience is also associated with performance, suggesting that knowledge gained over time may contribute to stronger results.
3. Working hours may have a relationship with performance, but simply increasing working hours should not automatically be treated as a performance-improvement strategy.
4. HR should use these findings as evidence for further investigation rather than treating correlation as proof of causation.

## 9. Recommendations
- Provide targeted training to employees whose skill gaps are identified.
- Compare performance across different experience levels.
- Monitor workload and working hours to avoid assuming that longer hours always produce better performance.
- Add more HR variables in a real project, such as absenteeism, job role, satisfaction, manager rating, project workload, promotion history, and compensation.
- Validate the model on future employee records before deploying it.

## 10. Important Limitation
This is a demonstration using synthetic data because the original company dataset was not supplied. The numerical findings and model metrics must **not** be interpreted as real company findings.

## 11. How to Run
1. Install Python 3.10+.
2. Open a terminal in the project folder.
3. Run:
   `pip install -r requirements.txt`
4. Run:
   `python src/employee_performance_analysis.py`
5. Open the files in `outputs/` to view statistics, model metrics, coefficients, and charts.

## 12. Files
- `data/employee_performance.csv` — synthetic example dataset
- `src/employee_performance_analysis.py` — complete analysis and ML code
- `outputs/` — statistics, metrics, coefficients, and charts
- `README.md` — project instructions
- `requirements.txt` — Python dependencies
- `report.md` — assignment-style report
