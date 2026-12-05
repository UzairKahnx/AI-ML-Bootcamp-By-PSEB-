# AI Usage & Satisfaction Regression

Data cleaning, preprocessing, and regression model comparison on `AI_Usage_and_Impact_on_Students_and_Professionals.csv` (300 rows, 19 columns) to predict **`Satisfaction_Score`**.

## Files

- `AI_Usage_and_Impact_on_Students_and_Professionals.csv` — Raw dataset covering student and professional AI usage metrics.
- `AI_Usage_Satisfaction_Regression_UzairUllah_Khan.ipynb` — Google Colab / Jupyter notebook with exploratory inspection, cleaning, encoding, scaling, modeling, and visualizations.
- `train_regression.py` — Standalone Python script reproducing the full preprocessing and evaluation pipeline.
- `requirements.txt` — Python dependencies.

## Workflow Summary

1. **Numeric Text Parsing:** Removed `"yrs"`, `"hrs"`, `"$"`, and `","` from text-formatted numeric columns (`Age`, `Monthly_Income`, `AI_Usage_Hours_Per_Day`, `Monthly_AI_Cost`, `Time_Saved_Hours_Per_Week`, `Work_or_Study_Hours_Per_Day`).
2. **Text Normalization:** Trimmed whitespace and standardized variant spellings/abbreviations across `Gender`, `Country`, `Education_Level`, and `AI_Tool`.
3. **Missing Value Imputation:** Imputed continuous numeric columns with the median, and discrete numeric & categorical columns with the mode.
4. **Encoding & Feature Selection:** Ordinal-encoded `Education_Level` and `User_Type`, one-hot encoded `Gender`, `Country`, `AI_Tool`, `AI_Purpose`, and `Would_Recommend` (`drop_first=True`), and dropped `User_ID`, `Tasks_Performed`, and `Profession`.
5. **Train/Test Split & Scaling:** 80/20 split (`random_state=42`) with `StandardScaler` fit on training features only.

## Model Comparison (Test Set)

| Model | MAE | MSE | RMSE | R² |
| --- | ---: | ---: | ---: | ---: |
| **Linear Regression** | **0.7779** | **0.9661** | **0.9829** | **0.5561** |
| Decision Tree | 0.8000 | 1.1667 | 1.0801 | 0.4639 |
| Random Forest | 0.8235 | 1.0889 | 1.0435 | 0.4997 |

## How to Run

```bash
pip install -r requirements.txt
python train_regression.py
```
