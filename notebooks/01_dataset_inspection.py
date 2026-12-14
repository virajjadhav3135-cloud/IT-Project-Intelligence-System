import pandas as pd

file_path = r"C:\Users\VIRAJ JADHAV\OneDrive\Desktop\ML_Datasets\SEERA_Raw_Data.xlsx"

# Load Effort Sheet
df = pd.read_excel(
    file_path,
    sheet_name="Effort",
    header=1,
    engine="openpyxl"
)

# Rename Columns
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

# Convert columns to numeric
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

print("===== CLEANED EFFORT DATASET =====")

print("\nFirst 10 Rows:")
print(df.head(10).to_string(index=False))

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDataset Shape:", df.shape)

print("\nAnalysis Completed Successfully!")