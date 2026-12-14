
import pandas as pd

file_path = r"C:\Users\VIRAJ JADHAV\OneDrive\Desktop\ML_Datasets\SEERA_Raw_Data.xlsx"

# Load dataset
df = pd.read_excel(
    file_path,
    sheet_name="SEERA dataset",
    header=1
)

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

print("Original Dataset Shape:", df.shape)

# Remove columns not suitable for Option A
drop_columns = [
    "ProjID",
    "Actual duration",
    "% project gain (loss)",
    "Estimated effort"
]

df_clean = df.drop(columns=drop_columns)

# Remove features having more than 50% missing values
missing_percentage = df_clean.isnull().mean() * 100

high_missing_columns = missing_percentage[
    missing_percentage > 50
].index.tolist()

df_clean = df_clean.drop(columns=high_missing_columns)

print("\nRemoved Columns:")
print(drop_columns + high_missing_columns)

print("\nCleaned Dataset Shape:", df_clean.shape)

print("\nRemaining Missing Values:")
print(df_clean.isnull().sum().sort_values(ascending=False).head(15))

print("\nTarget Column Check:")
print(df_clean["Actual effort"].isnull().sum())

print("\nFinal Columns:")
print(df_clean.columns.tolist())

# Check missing value columns

print("\nSize of Organization - Value Counts:")
print(df_clean["Size of organization"].value_counts(dropna=False).sort_index())

print("\nSize of IT Department - Value Counts:")
print(df_clean["Size of IT department"].value_counts(dropna=False).sort_index())

# Check data types
print("\nData Types:")
print(df_clean[[
    "Size of organization",
    "Size of IT department",
    "Object points",
    "Customer organization type"
]].dtypes)

# Check Object Points values
print("\nObject Points - Unique Values:")
print(df_clean["Object points"].unique())

import numpy as np

# Replace '?' with NaN
df_clean = df_clean.replace("?", np.nan)

# Convert Object points into numeric format
df_clean["Object points"] = pd.to_numeric(
    df_clean["Object points"],
    errors="coerce"
)

# Fill missing values using median
median_org = df_clean["Size of organization"].median()
median_it = df_clean["Size of IT department"].median()

df_clean["Size of organization"] = (
    df_clean["Size of organization"].fillna(median_org)
)

df_clean["Size of IT department"] = (
    df_clean["Size of IT department"].fillna(median_it)
)

print("\nMedian Size of Organization:", median_org)
print("Median Size of IT Department:", median_it)

print("\nObject Points Missing Values:")
print(df_clean["Object points"].isnull().sum())

print("\nRemaining Missing Values:")
print(df_clean.isnull().sum().sort_values(ascending=False).head(15))

print("\nFinal Dataset Shape:", df_clean.shape)

# Complete Missing Values Analysis

missing = df_clean.isnull().sum()

missing_report = pd.DataFrame({
    "Missing Count": missing,
    "Missing Percentage": (missing / len(df_clean)) * 100
})

missing_report = missing_report[
    missing_report["Missing Count"] > 0
].sort_values(by="Missing Count", ascending=False)

print("\nComplete Missing Values Report:")
print(missing_report)

print("\nTotal Missing Values:", df_clean.isnull().sum().sum())

# Check categorical columns
categorical_cols = df_clean.select_dtypes(
    include=["object"]
).columns

print("\nCategorical Columns:", len(categorical_cols))

for col in categorical_cols:
    print(f"\n{col}")
    print(df_clean[col].value_counts(dropna=False).head(10))

# Separate numerical and categorical features

target = "Actual effort"

X = df_clean.drop(columns=[target])
y = df_clean[target]

# Convert numeric-looking object columns
for col in X.columns:
    converted = pd.to_numeric(X[col], errors="coerce")

    if converted.notna().sum() == X[col].notna().sum():
        X[col] = converted

# Identify feature types
numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("\nNumerical Features:", len(numeric_features))
print(numeric_features)

print("\nCategorical Features:", len(categorical_features))
print(categorical_features)

print("\nTarget Shape:", y.shape)
# Check important feature values

check_columns = [
    "Organization type",
    "Role in organization",
    "Development type",
    "Application domain",
    "Team size",
    "Daily working hours",
    "Programming language used",
    "DBMS used",
    "Government policy impact",
    "Product complexity"
]

for col in check_columns:
    print(f"\n{col}")
    print(df_clean[col].value_counts(dropna=False).head(15))
    # Identify nominal categorical columns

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

print("\nNominal Categorical Features:")

for col in categorical_features:
    print(f"\n{col}")
    print("Unique Values:", sorted(df_clean[col].dropna().unique()))

print("\nTotal Nominal Features:", len(categorical_features))
# Inspect General Information sheet

file_path = r"C:\Users\VIRAJ JADHAV\OneDrive\Desktop\ML_Datasets\SEERA_Raw_Data.xlsx"

general_info = pd.read_excel(
    file_path,
    sheet_name="General Information",
    header=None
)

print(general_info.to_string(index=False, header=False))
sheets_to_check = [
    "Size",
    "Project",
    "Product",
    "Environment",
    "Users"
]

for sheet in sheets_to_check:
    print("\n" + "=" * 60)
    print("SHEET:", sheet)
    print("=" * 60)

    temp_df = pd.read_excel(
        file_path,
        sheet_name=sheet,
        header=None
    )

    print(temp_df.head(8).to_string(index=False, header=False))
    sheets_to_check = [
    "Size",
    "Project",
    "Product",
    "Environment"
]

for sheet in sheets_to_check:
    print("\n" + "=" * 60)
    print("SHEET:", sheet)
    print("=" * 60)

    temp_df = pd.read_excel(
        file_path,
        sheet_name=sheet,
        header=None
    )

    print(temp_df.head(8).to_string(index=False, header=False))
    print("TOTAL COLUMNS:", len(df_clean.columns))

print("\nALL DATASET COLUMNS:")

for i, col in enumerate(df_clean.columns, start=1):
    print(i, ":", col)
    columns_to_check = [
    "Organization id",
    "Organization type",
    "Role in organization",
    "Customer organization type",
    "Development type",
    "Application domain",
    "Other sizing method",
    "Methodology",
    "Programming language used",
    "DBMS used",
    "Precedentedness",
    "Government policy impact",
    "Product complexity",
    "Security requirements",
    "Reliability requirements"
]

for col in columns_to_check:
    print("\n" + "=" * 50)
    print("COLUMN:", col)
    print("UNIQUE VALUES:", sorted(df_clean[col].dropna().unique().tolist()))
    print("MISSING VALUES:", df_clean[col].isna().sum())
for col in X.columns:

    print("\n" + "=" * 50)
    print("COLUMN:", col)

    print("Unique Count:", X[col].nunique())

    print("Sample Values:")
    print(X[col].dropna().unique()[:15])

    print("Missing:", X[col].isna().sum())
    missing_report = pd.DataFrame({
    "Missing Values": df_clean.isnull().sum(),
    "Missing Percentage": (
        df_clean.isnull().sum() / len(df_clean) * 100
    )
})

missing_report = missing_report[
    missing_report["Missing Values"] > 0
].sort_values(
    by="Missing Percentage",
    ascending=False
)

print(missing_report.to_string())
print("TARGET VARIABLE: Actual effort")

print("\nStatistical Summary:")
print(y.describe())

print("\nSkewness:")
print(y.skew())

print("\nMinimum Effort:", y.min())
print("Maximum Effort:", y.max())

print("\nZero Values:", (y == 0).sum())
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))

plt.hist(y, bins=25, edgecolor="black")

plt.title("Distribution of Actual Project Effort")
plt.xlabel("Actual Effort")
plt.ylabel("Number of Projects")

plt.grid(axis="y", alpha=0.3)
plt.show()


plt.figure(figsize=(10, 3))

plt.boxplot(y, vert=False)

plt.title("Actual Effort - Boxplot")
plt.xlabel("Actual Effort")

plt.grid(axis="x", alpha=0.3)
plt.show()







