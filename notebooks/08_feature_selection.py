
import pandas as pd
import numpy as np

# Step 1: Load original dataset
file_path = r"C:\Users\VIRAJ JADHAV\OneDrive\Desktop\ML_Datasets\SEERA_Raw_Data.xlsx"

df = pd.read_excel(
    file_path,
    sheet_name="SEERA dataset",
    header=1
)

# Step 2: Clean column names
df.columns = df.columns.str.strip()
# Step 2.1: Replace '?' with missing values
df = df.replace(r"^\s*\?\s*$", float("nan"), regex=True)

# Step 2.2: Check missing values
print("\n========== MISSING VALUES ==========")

missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)

print(missing)
print("\nTotal Missing Values:", df.isnull().sum().sum())

# Step 3: Columns excluded from model

drop_columns = [
    "ProjID",
    "Organization id",
    "Actual duration",
    "% project gain (loss)",
    "Estimated effort",
    "Estimated size",
    "Outsourcing impact",
    "Degree of standards usage",

    # Features not safely available before project starts
    "Team continuity",
    "Team cohesion",
    "Users stability",
    "Requirment stability",
    "Process reengineering",
    "Schedule quality"
]

# Create final dataset
df_clean = df.drop(columns=drop_columns, errors="ignore")

# Separate input features and target
target = "Actual effort"

X = df_clean.drop(columns=[target])
X.to_csv("project_features.csv", index=False)
y = df_clean[target]

print("\n========== CORRECTED FEATURE SELECTION ==========")
print("Original Dataset Shape:", df.shape)
print("After Excluding Columns:", df_clean.shape)
print("Input Features:", X.shape[1])
print("Target:", target)

print("\n========== EXCLUDED COLUMNS ==========")
print([col for col in drop_columns if col in df.columns])

print("\n========== FINAL INPUT FEATURES ==========")
for i, col in enumerate(X.columns, 1):
    print(i, col)


print("\nFeature Selection Check Completed!")

print("\n========== FEATURE TYPE ANALYSIS ==========")

for col in X.columns:
    print(
        f"{col} | "
        f"Data Type: {X[col].dtype} | "
        f"Unique Values: {X[col].nunique()} | "
        f"Sample Values: {X[col].dropna().unique()[:8]}"
    )

print("\nFeature Type Analysis Completed!")

# Convert numeric-looking object columns into numeric values
for col in X.columns:
    if X[col].dtype == "object":
        X[col] = pd.to_numeric(X[col], errors="coerce")

# Nominal categorical features
categorical_features = [
    "Organization type",
    "Role in organization",
    "Customer organization type",
    "Development type",
    "Application domain",
    "Other sizing method",
    "Methodology",
    "Programming language used",
    "DBMS used"
]

# Keep only columns that actually exist
categorical_features = [
    col for col in categorical_features if col in X.columns
]

# Remaining columns are treated as numeric for now
numerical_features = [
    col for col in X.columns if col not in categorical_features
]

print("\n========== FEATURE GROUPS ==========")
print("Categorical Features:", len(categorical_features))
print("Numerical Features:", len(numerical_features))

print("\nCategorical Columns:")
print(categorical_features)

print("\nNumerical Columns:")
print(numerical_features)

print("\n========== DATA TYPE CHECK ==========")
print(X.dtypes.value_counts())

print("\nData Type Correction Completed!")

from sklearn.model_selection import train_test_split

# Convert target to numeric
y = pd.to_numeric(y, errors="coerce")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\n========== TRAIN TEST SPLIT ==========")

print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)

print("\nTrain-Test Split Completed!")

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Numerical preprocessing
numerical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform testing data
X_test_processed = preprocessor.transform(X_test)

print("\n========== PREPROCESSING RESULTS ==========")
print("Training Data Shape:", X_train_processed.shape)
print("Testing Data Shape:", X_test_processed.shape)
print("Missing Values After Processing:",
      np.isnan(X_train_processed.toarray() if hasattr(X_train_processed, "toarray")
               else X_train_processed).sum())

print("\nPreprocessing Completed Successfully!")

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

# Initialize Models
models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=5,
        random_state=42
    ),

    "XGBoost": XGBRegressor(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        random_state=42,
        objective="reg:squarederror"
    )
}

# Train Models
print("\n========== MODEL TRAINING ==========")

trained_models = {}

for name, model in models.items():
    print(f"\nTraining {name}...")

    model.fit(X_train_processed, y_train)

    trained_models[name] = model

    print(f"{name} Training Completed!")

print("\nAll Models Trained Successfully!")

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Evaluate all trained models
results = []

print("\n========== MODEL EVALUATION ==========")

for name, model in trained_models.items():

    predictions = model.predict(X_test_processed)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2 Score": round(r2, 4)
    })

# Display comparison
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by="RMSE")

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

print("\nBest Model Based on RMSE:")
print(results_df.iloc[0]["Model"])

print("\nModel Evaluation Completed!")

from sklearn.compose import TransformedTargetRegressor

log_models = {
    "Linear Regression (Log)": LinearRegression(),

    "Random Forest (Log)": RandomForestRegressor(
        n_estimators=200,
        max_depth=5,
        random_state=42
    ),

    "XGBoost (Log)": XGBRegressor(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        random_state=42,
        objective="reg:squarederror"
    )
}

log_results = []

print("\n========== LOG TARGET MODEL TRAINING ==========")

for name, base_model in log_models.items():

    model = TransformedTargetRegressor(
        regressor=base_model,
        func=np.log1p,
        inverse_func=np.expm1
    )

    model.fit(X_train_processed, y_train)

    predictions = model.predict(X_test_processed)
    predictions = np.maximum(predictions, 0)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    log_results.append({
        "Model": name,
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2 Score": round(r2, 4)
    })

log_results_df = pd.DataFrame(log_results)

print("\n========== LOG MODEL COMPARISON ==========")
print(log_results_df.to_string(index=False))

print("\nLog Transformation Testing Completed!")

# Final XGBoost Log Model

final_model = TransformedTargetRegressor(
    regressor=XGBRegressor(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        random_state=42,
        objective="reg:squarederror"
    ),
    func=np.log1p,
    inverse_func=np.expm1
)

# Train final model
final_model.fit(X_train_processed, y_train)

# Predictions
final_predictions = final_model.predict(X_test_processed)
final_predictions = np.maximum(final_predictions, 0)

# Compare Actual vs Predicted
comparison = pd.DataFrame({
    "Actual Effort": y_test.values,
    "Predicted Effort": np.round(final_predictions, 2)
})

comparison["Absolute Error"] = np.abs(
    comparison["Actual Effort"] - comparison["Predicted Effort"]
)

print("\n========== ACTUAL VS PREDICTED ==========")
print(comparison.head(10).to_string(index=False))

print("\nFinal Model R2 Score:",
      round(r2_score(y_test, final_predictions), 4))

print("\nFinal Model Prediction Check Completed!")

from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline

# Build complete pipeline
cv_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", TransformedTargetRegressor(
        regressor=XGBRegressor(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            random_state=42,
            objective="reg:squarederror"
        ),
        func=np.log1p,
        inverse_func=np.expm1
    ))
])

# 5-Fold Cross Validation
cv = KFold(n_splits=5, shuffle=True, random_state=42)

scores = cross_validate(
    cv_model,
    X_train,
    y_train,
    cv=cv,
    scoring={
        "MAE": "neg_mean_absolute_error",
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2"
    }
)

print("\n========== 5-FOLD CROSS VALIDATION ==========")

print("Average MAE:", round(-scores["test_MAE"].mean(), 2))
print("Average RMSE:", round(-scores["test_RMSE"].mean(), 2))
print("Average R2:", round(scores["test_R2"].mean(), 4))

print("\nCross Validation Completed!")
import joblib

final_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", TransformedTargetRegressor(
        regressor=XGBRegressor(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            random_state=42,
            objective="reg:squarederror"
        ),
        func=np.log1p,
        inverse_func=np.expm1
    ))
])

final_pipeline.fit(X, y)

joblib.dump(
    final_pipeline,
    r"C:\Users\VIRAJ JADHAV\OneDrive\Desktop\IT_Project_Intelligence_System\models\it_project_effort_model.pkl"
)
print("\nFinal Model Saved Successfully!")
print("\n========== FEATURE INPUT OPTIONS ==========")

for column in X.columns:
    print(f"\n{column}")
    print("Unique Values:", sorted(X[column].dropna().unique().tolist())[:20])









