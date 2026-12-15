# IT Project Intelligence System

### Smart AI-Based Software Project Effort Estimation


## 🚀 Live Demo

[Click Here to View Live Project](https://it-project-intelligence-system-eseihwh4bsurkpddbmwmyx.streamlit.app/)

## About The Project

The IT Project Intelligence System is a Machine Learning-based web application designed to estimate software development project effort using project planning and organizational information.

It uses an XGBoost Regression model to predict the estimated effort required for software development projects.

## Key Features

- AI-Based Project Effort Estimation
- XGBoost Machine Learning Model
- 61 Input Features
- Interactive Streamlit Application
- Project Prediction
- Prediction History
- Analytics Dashboard
- PDF Prediction Reports

## Machine Learning Model

| Parameter | Details |
|---|---|
| Problem Type | Regression |
| Algorithm | XGBoost Regressor |
| Dataset Size | 120 Records |
| Input Features | 61 |
| Target Variable | Actual Effort |
| Transformation | Log Transformation |

## Model Performance

| Metric | Score |
|---|---:|
| MAE | 5075.56 |
| RMSE | 8199.79 |
| R² Score | 0.5934 |
| 5-Fold CV R² | 0.4022 |

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Streamlit
- Matplotlib
- Joblib
- ReportLab

## Project Structure

```text
IT_Project_Intelligence_System/
│
├── app/
│   └── app.py
├── models/
│   └── it_project_effort_model.pkl
├── notebooks/
│   ├── 01_dataset_inspection.py
│   ├── 02_data_analysis.py
│   ├── 03_feature_analysis.py
│   ├── 04_check_sheets.py
│   ├── 05_final_dataset_check.py
│   ├── 06_data_cleaning.py
│   ├── 07_target_transformation.py
│   ├── 08_feature_selection.py
│   └── 09_model_preparation.py
│
├── project_features.csv
├── log_transformed_effort.png
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/virajjadhav3135-cloud/IT-Project-Intelligence-System.git
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app/app.py
```

## Application Modules

1. Home
2. Project Prediction
3. Prediction History
4. Analytics Dashboard
5. About Project

## Future Improvements

- Train using a larger dataset.
- Improve prediction accuracy.
- Explore additional regression algorithms.
- Add more project analytics.
- Deploy the application online.

## Author

**Viraj Santosh Jadhav**

AI & ML Diploma Student

GitHub: [virajjadhav3135-cloud](https://github.com/virajjadhav3135-cloud)

---

*Developed as a Machine Learning Portfolio Project.*
