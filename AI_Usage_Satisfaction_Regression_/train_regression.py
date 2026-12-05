"""Reproducible data cleaning and regression model comparison script.

Mirrors the preprocessing, encoding, train/test split, scaling, and
regression evaluation pipeline from AI_Usage_Satisfaction_Regression_UzairUllah_Khan.ipynb.
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor


def parse_numeric_text(val):
    if pd.isna(val):
        return np.nan
    cleaned = re.sub(r"[^0-9.\-]", "", str(val).strip())
    return float(cleaned) if cleaned not in ("", ".", "-") else np.nan


def clean_and_prepare(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    numeric_cols = [
        "Age",
        "Monthly_Income",
        "AI_Usage_Hours_Per_Day",
        "Monthly_AI_Cost",
        "Productivity_Score",
        "Accuracy_Rating",
        "Satisfaction_Score",
        "Time_Saved_Hours_Per_Week",
        "Work_or_Study_Hours_Per_Day",
    ]
    for col in numeric_cols:
        df[col] = df[col].apply(parse_numeric_text)

    text_cols = [
        "Gender",
        "Country",
        "User_Type",
        "Education_Level",
        "AI_Tool",
        "AI_Purpose",
        "Would_Recommend",
    ]
    for col in text_cols:
        df[col] = df[col].apply(
            lambda x: re.sub(r"\s+", " ", str(x).strip()) if pd.notna(x) else np.nan
        )

    gender_map = {
        "male": "Male",
        "m": "Male",
        "female": "Female",
        "f": "Female",
        "other": "Other",
        "non-binary": "Non-Binary",
    }
    country_map = {
        "u.k.": "United Kingdom",
        "uk": "United Kingdom",
        "united kingdom": "United Kingdom",
        "united states of america": "United States",
        "usa": "United States",
        "u.s.a.": "United States",
        "united states": "United States",
        "india": "India",
        "canada": "Canada",
        "pakistan": "Pakistan",
        "philippines": "Philippines",
        "brazil": "Brazil",
        "australia": "Australia",
        "nigeria": "Nigeria",
        "germany": "Germany",
        "france": "France",
        "kenya": "Kenya",
    }
    education_map = {
        "high school": "High School",
        "hs": "High School",
        "diploma": "Diploma",
        "undergraduate": "Undergraduate",
        "undergrad": "Undergraduate",
        "bachelor's": "Bachelor's",
        "bachelors": "Bachelor's",
        "bachelor's degree": "Bachelor's",
        "ba/bsc": "Bachelor's",
        "master's": "Master's",
        "masters": "Master's",
        "master's degree": "Master's",
        "ma/msc": "Master's",
        "phd": "PhD",
        "ph.d.": "PhD",
    }
    ai_tool_map = {
        "chatgpt": "ChatGPT",
        "chat gpt": "ChatGPT",
        "google gemini": "Google Gemini",
        "gemini": "Google Gemini",
        "microsoft copilot": "Microsoft Copilot",
        "copilot": "Microsoft Copilot",
        "claude": "Claude",
        "perplexity ai": "Perplexity AI",
        "grammarly": "Grammarly",
        "meta ai": "Meta AI",
        "deepseek": "DeepSeek",
    }

    df["Gender"] = df["Gender"].apply(
        lambda x: gender_map.get(x.lower(), x.title()) if pd.notna(x) else np.nan
    )
    df["Country"] = df["Country"].apply(
        lambda x: country_map.get(x.lower(), x.title()) if pd.notna(x) else np.nan
    )
    df["Education_Level"] = df["Education_Level"].apply(
        lambda x: education_map.get(x.lower(), x.title()) if pd.notna(x) else np.nan
    )
    df["AI_Tool"] = df["AI_Tool"].apply(
        lambda x: ai_tool_map.get(x.lower(), x) if pd.notna(x) else np.nan
    )
    df["User_Type"] = df["User_Type"].apply(
        lambda x: x.title() if pd.notna(x) else np.nan
    )
    df["AI_Purpose"] = df["AI_Purpose"].apply(
        lambda x: x.title() if pd.notna(x) else np.nan
    )
    df["Would_Recommend"] = df["Would_Recommend"].apply(
        lambda x: x.title() if pd.notna(x) else np.nan
    )

    continuous_numeric_cols = [
        "Monthly_Income",
        "AI_Usage_Hours_Per_Day",
        "Productivity_Score",
        "Time_Saved_Hours_Per_Week",
        "Work_or_Study_Hours_Per_Day",
    ]
    discrete_numeric_cols = [
        "Age",
        "Monthly_AI_Cost",
        "Accuracy_Rating",
        "Satisfaction_Score",
    ]
    categorical_cols = [
        "Gender",
        "Country",
        "User_Type",
        "Education_Level",
        "AI_Tool",
        "AI_Purpose",
        "Would_Recommend",
    ]

    for col in continuous_numeric_cols:
        df[col] = df[col].fillna(df[col].median())
    for col in discrete_numeric_cols:
        df[col] = df[col].fillna(df[col].mode()[0])
    for col in categorical_cols:
        df[col] = df[col].fillna(df[col].mode()[0])
    for col in ["Profession", "Tasks_Performed"]:
        df[col] = df[col].fillna(df[col].mode()[0])

    education_order = {
        "High School": 0,
        "Diploma": 1,
        "Undergraduate": 2,
        "Bachelor's": 3,
        "Master's": 4,
        "PhD": 5,
    }
    user_type_order = {"Student": 0, "Professional": 1}

    df["Education_Level"] = df["Education_Level"].map(education_order)
    df["User_Type"] = df["User_Type"].map(user_type_order)

    one_hot_cols = ["Gender", "Country", "AI_Tool", "AI_Purpose", "Would_Recommend"]
    df = pd.get_dummies(df, columns=one_hot_cols, drop_first=True, dtype=int)

    df = df.drop(columns=["User_ID", "Tasks_Performed", "Profession"])
    return df


def train_and_evaluate(df: pd.DataFrame) -> pd.DataFrame:
    X = df.drop(columns=["Satisfaction_Score"])
    y = df["Satisfaction_Score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    numeric_feature_cols = [
        "Age",
        "Monthly_Income",
        "AI_Usage_Hours_Per_Day",
        "Monthly_AI_Cost",
        "Productivity_Score",
        "Accuracy_Rating",
        "Time_Saved_Hours_Per_Week",
        "Work_or_Study_Hours_Per_Day",
    ]

    scaler = StandardScaler()
    X_train[numeric_feature_cols] = scaler.fit_transform(X_train[numeric_feature_cols])
    X_test[numeric_feature_cols] = scaler.transform(X_test[numeric_feature_cols])

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    }

    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        results.append(
            {
                "Model": name,
                "MAE": round(mae, 4),
                "MSE": round(mse, 4),
                "RMSE": round(rmse, 4),
                "R2": round(r2, 4),
            }
        )

    return pd.DataFrame(results)


def main():
    data_path = Path(__file__).resolve().parent / "AI_Usage_and_Impact_on_Students_and_Professionals.csv"
    df = clean_and_prepare(data_path)
    results_df = train_and_evaluate(df)
    print("Model Evaluation Comparison Table (Test Set):")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
