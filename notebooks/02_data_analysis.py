import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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

print("===== STATISTICAL ANALYSIS =====")
print(df.describe().to_string())

print("\n===== CORRELATION WITH ACTUAL EFFORT =====")
print(df.corr(numeric_only=True)["Actual_Effort"].sort_values(ascending=False))

# Correlation Heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("SEERA Dataset Correlation Heatmap")
plt.tight_layout()
plt.show()

print("\nEDA COMPLETED SUCCESSFULLY!")

sheets_to_check = [
    "General Information",
    "Size",
    "Effort",
    "Project",
    "Product"
]

for sheet in sheets_to_check:
    print("\n" + "=" * 60)
    print("SHEET:", sheet)
    print("=" * 60)

    sheet_data = pd.read_excel(
        file_path,
        sheet_name=sheet,
        header=None,
        engine="openpyxl"
    )

    print("Shape:", sheet_data.shape)
    print(sheet_data.head(8).to_string(index=False))

for sheet in ["General Information", "Size", "Effort", "Project", "Product"]:
    print("\n==========", sheet, "==========")

    data = pd.read_excel(
        file_path,
        sheet_name=sheet,
        header=None,
        engine="openpyxl"
    )

    print("Shape:", data.shape)
    print(data.head(8).to_string(index=False))
