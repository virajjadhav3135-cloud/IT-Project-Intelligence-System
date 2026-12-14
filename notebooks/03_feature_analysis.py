import pandas as pd

file_path = r"C:\Users\VIRAJ JADHAV\OneDrive\Desktop\ML_Datasets\SEERA_Raw_Data.xlsx"

df = pd.read_excel(
    file_path,
    sheet_name="Effort",
    header=1,
    engine="openpyxl"
)

df.columns = [
    "Project_ID",
    "Estimated_Duration",
    "Team_Size",
    "Dedicated_Team_Members",
    "Daily_Working_Hours",
    "Monthly_Working_Hours",
    "Estimated_Effort",
    "Actual_Duration",
    "Actual_Effort"
]

for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

print("===== FEATURE RELATIONSHIP ANALYSIS =====")

print("\nChecking Estimated Effort Calculation:")

df["Calculated_Estimated_Effort"] = (
    df["Estimated_Duration"] *
    df["Team_Size"] *
    df["Monthly_Working_Hours"]
)

print(df[[
    "Estimated_Effort",
    "Calculated_Estimated_Effort"
]].head(10).to_string(index=False))

print("\nChecking Team Size Relationship:")

print(
    df[[
        "Team_Size",
        "Dedicated_Team_Members"
    ]].head(10).to_string(index=False)
)

print("\nFeature Analysis Completed!")
print("\n===== FORMULA VERIFICATION =====")

df["Formula_1"] = (
    df["Estimated_Duration"]
    * df["Team_Size"]
    * df["Monthly_Working_Hours"]
)

df["Formula_2"] = (
    df["Estimated_Duration"]
    * df["Dedicated_Team_Members"]
    * df["Monthly_Working_Hours"]
)

print("\nFormula 1 Matching Rows:")
print((df["Formula_1"] == df["Estimated_Effort"]).sum())

print("\nFormula 2 Matching Rows:")
print((df["Formula_2"] == df["Estimated_Effort"]).sum())

print("\nMismatched Records:")

print(
    df.loc[
        df["Formula_1"] != df["Estimated_Effort"],
        [
            "Project_ID",
            "Estimated_Duration",
            "Team_Size",
            "Dedicated_Team_Members",
            "Monthly_Working_Hours",
            "Estimated_Effort",
            "Formula_1",
            "Formula_2"
        ]
    ].to_string(index=False)
)

print("\n===== FORMULA VERIFICATION SUMMARY =====")

formula1_match = df["Formula_1"] == df["Estimated_Effort"]
formula2_match = df["Formula_2"] == df["Estimated_Effort"]

print("Formula 1 Matches:", formula1_match.sum())
print("Formula 2 Matches:", formula2_match.sum())

print("Both Formulas Match:",
      (formula1_match & formula2_match).sum())

print("Only Formula 1 Matches:",
      (formula1_match & ~formula2_match).sum())

print("Only Formula 2 Matches:",
      (~formula1_match & formula2_match).sum())

print("Neither Formula Matches:",
      (~formula1_match & ~formula2_match).sum())

print("\n===== RECORDS MATCHING NEITHER FORMULA =====")

print(
    df.loc[
        ~(formula1_match | formula2_match),
        [
            "Project_ID",
            "Estimated_Duration",
            "Team_Size",
            "Dedicated_Team_Members",
            "Monthly_Working_Hours",
            "Estimated_Effort",
            "Formula_1",
            "Formula_2"
        ]
    ].to_string(index=False)
)
excel_file = pd.ExcelFile(file_path)

print("Available Sheets:")
for sheet in excel_file.sheet_names:
    print("-", sheet)
