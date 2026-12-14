

import pandas as pd

file_path = r"C:\Users\VIRAJ JADHAV\OneDrive\Desktop\ML_Datasets\SEERA_Raw_Data.xlsx"

excel_file = pd.ExcelFile(file_path)

for sheet in excel_file.sheet_names:
    data = pd.read_excel(
        file_path,
        sheet_name=sheet,
        header=1
    )

    print("\n==========", sheet, "==========")
    print("Total Columns:", len(data.columns))

    for col in data.columns:
        print("-", col)

