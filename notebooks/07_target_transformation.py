

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Load original dataset
file_path = r"C:\Users\VIRAJ JADHAV\OneDrive\Desktop\ML_Datasets\SEERA_Raw_Data.xlsx"

df = pd.read_excel(
    file_path,
    sheet_name="SEERA dataset",
    header=1
)

# Step 2: Select target variable
y = pd.to_numeric(df["Actual effort"], errors="coerce").dropna()

# Step 3: Apply Log Transformation
y_log = np.log1p(y)

# Step 4: Compare Skewness
print("Original Skewness:", y.skew())
print("Transformed Skewness:", y_log.skew())

# Step 5: Plot transformed distribution
plt.figure(figsize=(10, 5))

plt.hist(y_log, bins=25, edgecolor="black")

plt.title("Distribution of Log Transformed Actual Effort")
plt.xlabel("Log Actual Effort")
plt.ylabel("Number of Projects")

plt.grid(axis="y", alpha=0.3)

# Step 6: Save histogram
plt.savefig("log_transformed_effort.png")
plt.close()

print("\nHistogram saved successfully!")
