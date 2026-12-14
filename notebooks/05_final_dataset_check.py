
import pandas as pd

file_path = r"C:\Users\VIRAJ JADHAV\OneDrive\Desktop\ML_Datasets\SEERA_Raw_Data.xlsx"

df = pd.read_excel(file_path, sheet_name="SEERA dataset", header=1)

print("Dataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum().sort_values(ascending=False).head(20))

print("\nDuplicate Rows:", df.duplicated().sum())

print("\nDataset Information:")
df.info()

print("\nActual Effort Statistics:")
print(df["Actual effort"].describe())
