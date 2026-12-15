

import streamlit as st
import pandas as pd
import joblib
import os
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.units import mm
from io import BytesIO
from datetime import datetime, timezone
from zoneinfo import ZoneInfo


st.set_page_config(
    page_title="IT Project Intelligence System",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
div.stButton > button {
    background: linear-gradient(90deg, #2563EB, #9333EA);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px 25px;
    font-size: 18px;
    font-weight: bold;
    transition: 0.3s;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #1D4ED8, #7E22CE);
    color: white;
    border: none;
    transform: scale(1.02);
}
</style>
""", unsafe_allow_html=True)


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "it_project_effort_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "project_features.csv")
HISTORY_PATH = os.path.join(BASE_DIR, "prediction_history.csv")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

model = load_model()
data = load_data()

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
# Sidebar Navigation
st.sidebar.title("🚀 Navigation")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Select Section",
    [
        "Home",
        "Project Prediction",
        "Prediction History",
        "Analytics Dashboard",
        "About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info("AI-Based Software Project Effort Estimation")

if page == "Home":

    st.title("🏠 Welcome to IT Project Intelligence System")

    st.write(
        "An AI-powered platform for intelligent "
        "software project effort estimation."
    )

    st.success("Machine Learning Model Loaded Successfully!")

    col1, col2, col3 = st.columns(3)

    col1.metric("📁 Dataset Records", "120")
    col2.metric("🧠 Input Features", "61")
    col3.metric("🤖 ML Algorithm", "XGBoost")


elif page == "Project Prediction":

    st.title("📊 IT Project Intelligence System")
    st.subheader("AI-Based Software Project Effort Estimation")

    st.write(
        "Enter the project details below to estimate "
        "the software development effort using Machine Learning."
    )

    st.success("Machine Learning Model Loaded Successfully!")

    st.divider()

    st.header("📝 Project Details")

    input_data = {}

    columns = st.columns(2)

    for index, feature in enumerate(data.columns):
        with columns[index % 2]:
            valid_values = sorted(data[feature].dropna().unique().tolist())

            if feature in categorical_features:
                input_data[feature] = st.selectbox(
                    feature,
                    options=valid_values
                )
            else:
                default_value = float(data[feature].median())

                input_data[feature] = st.number_input(
                    feature,
                    value=default_value,
                    format="%.2f"
                )

    st.divider()


    if st.button("🔮 Predict Project Effort", use_container_width=True):

        input_df = pd.DataFrame([input_data], columns=data.columns)

        prediction = model.predict(input_df)[0]
        prediction = max(0, prediction)
            # Project Input Summary
        st.divider()
        st.subheader("📋 Project Input Summary")

        summary_col1, summary_col2 = st.columns(2)

        summary_col1.metric(
            "Total Input Features",
            len(input_data)
        )

        summary_col2.metric(
            "Estimated Project Effort",
            f"{prediction:,.2f}"
        )

        with st.expander("View All Project Details"):
            summary_df = pd.DataFrame(
                list(input_data.items()),
                columns=["Feature Name", "Input Value"]
            )

            st.dataframe(
                summary_df,
                use_container_width=True,
                hide_index=True
            )

            # Generate PDF Report
        pdf_buffer = BytesIO()
        pdf = canvas.Canvas(pdf_buffer, pagesize=A4)

        pdf.setTitle("IT Project Effort Estimation Report")

        width, height = A4

        pdf.setFillColor(colors.HexColor("#064E3B"))
        pdf.rect(0, height - 55*mm, width, 55*mm, fill=1)

        pdf.setFillColor(colors.white)
        pdf.setFont("Helvetica-Bold", 20)
        pdf.drawString(20*mm, height - 25*mm, "IT Project Intelligence System")

        pdf.setFont("Helvetica", 12)
        pdf.drawString(20*mm, height - 38*mm, "Software Project Effort Estimation Report")

        pdf.setFillColor(colors.black)
        pdf.setFont("Helvetica-Bold", 15)
        pdf.drawString(20*mm, height - 75*mm, "Prediction Summary")

        pdf.setFont("Helvetica", 11)
        pdf.drawString(
            20*mm, height - 90*mm,
            f"Prediction Date: {datetime.now().strftime('%d-%m-%Y %I:%M %p')}"
        )

        pdf.setFont("Helvetica-Bold", 14)
        pdf.setFillColor(colors.HexColor("#047857"))
        pdf.drawString(
            20*mm, height - 110*mm,
            f"Estimated Project Effort: {prediction:,.2f}"
        )

        pdf.setFillColor(colors.black)
        pdf.setFont("Helvetica", 10)
        pdf.drawString(20*mm, height - 130*mm, "Machine Learning Algorithm: XGBoost")
        pdf.drawString(20*mm, height - 140*mm, "Input Features: 61")

        pdf.setStrokeColor(colors.HexColor("#B8860B"))
        pdf.line(20*mm, height - 155*mm, width - 20*mm, height - 155*mm)

        pdf.setFont("Helvetica-Oblique", 9)
        pdf.drawString(
            20*mm, height - 170*mm,
            "Note: This is an ML-based estimate. Actual project effort may vary."
        )

        pdf.save()
        pdf_buffer.seek(0)
        st.download_button(
            label="📄 Download PDF Report",
            data=pdf_buffer,
            file_name="IT_Project_Effort_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )

        history_record = input_data.copy()

        history_record["Prediction Date & Time"] = datetime.now(
    ZoneInfo("Asia/Kolkata")
).strftime("%d-%m-%Y %I:%M:%S %p")
        

        history_record["Estimated Project Effort"] = round(
            float(prediction), 2
        )

        history_df = pd.DataFrame([history_record])

        if os.path.exists(HISTORY_PATH):
            history_df.to_csv(
                HISTORY_PATH,
                mode="a",
                header=False,
                index=False
            )
        else:
            history_df.to_csv(HISTORY_PATH, index=False)

        st.markdown(f"""
        <div class="prediction-card">
            <h2>📈 Estimated Project Effort</h2>
            <h1>{prediction:,.2f}</h1>
            <p>AI-Powered Prediction Result</p>
        </div>
        """, unsafe_allow_html=True)

        st.info(
            "Note: This is an ML-based estimate. "
            "Actual project effort may vary."
        )


    st.markdown("""
    <style>
    .dashboard-header {
        background: linear-gradient(120deg, #064E3B, #047857, #B8860B);
        padding: 28px;
        border-radius: 16px;
        color: white;
        margin-bottom: 25px;
        box-shadow: 0 5px 20px rgba(4, 120, 87, 0.25);
    }

    .dashboard-header h1 {
        color: #FFFFFF;
        font-size: 32px;
    }

    .dashboard-header p {
        color: #FEF3C7;
        font-size: 16px;
    }

    .dashboard-header h1 {
        color: white;
        font-size: 32px;
    }

    .dashboard-header p {
        color: #E0E7FF;
        font-size: 16px;
    }

    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #292524, #57534E, #92400E);
        padding: 22px;
        border-radius: 15px;
        border: 1px solid #D97706;
        box-shadow: 0 5px 15px rgba(120, 53, 15, 0.25);
    }

    div[data-testid="stMetric"] label,
    div[data-testid="stMetricLabel"] p {
        color: #FDE68A !important;
        font-weight: 600 !important;
    }

    div[data-testid="stMetricValue"] {
        color: #FFFFFF !important;
        font-weight: bold !important;
    }

    div[data-testid="stMetricDelta"] {
        color: #A7F3D0 !important;
    }

    /* Prediction History Table */
    div[data-testid="stDataFrame"] {
        border: 1px solid #B8860B;
        border-radius: 12px;
        overflow: hidden;
    }

    div[data-testid="stDataFrame"] [role="columnheader"] {
        background-color: #064E3B !important;
        color: #FEF3C7 !important;
        font-weight: bold !important;
    }

    div[data-testid="stDataFrame"] [role="gridcell"] {
        background-color: #292524 !important;
        color: #FFFFFF !important;
    }

    div[data-testid="stDataFrame"] [role="row"]:hover [role="gridcell"] {
        background-color: #047857 !important;
    }

    /* Download PDF Button - Blue Theme */
    div[data-testid="stDownloadButton"] button {
        background: linear-gradient(90deg, #2563EB, #4F46E5) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: bold !important;
    }

    div[data-testid="stDownloadButton"] button:hover {
        background: linear-gradient(90deg, #1D4ED8, #4338CA) !important;
        color: white !important;
    }

    /* Project Details Expander - Blue Theme */
    div[data-testid="stExpander"] summary {
        background: linear-gradient(90deg, #2563EB, #4F46E5) !important;
        color: white !important;
        border-radius: 10px !important;
        font-weight: bold !important;
    }

    div[data-testid="stExpander"] summary p {
        color: white !important;
        font-weight: bold !important;
    }

    </style>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="dashboard-header">
        <h1>🚀 IT Project Intelligence System</h1>
        <p>Smart AI-Based Software Project Effort Estimation</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    col1.metric("📁 Dataset Records", "120")
    col2.metric("🧠 Input Features", "61")
    col3.metric("🤖 ML Algorithm", "XGBoost")

    
# Prediction History Page
if page == "Prediction History":

    st.divider()
    st.header("🕘 Prediction History")

    if os.path.exists(HISTORY_PATH):

        history = pd.read_csv(HISTORY_PATH)

        display_columns = [
            "Prediction Date & Time",
            "Estimated Project Effort"
        ]

        styled_history = (
            history[display_columns]
            .iloc[::-1]
            .style
            .set_table_styles([
                {
                    "selector": "th",
                    "props": [
                        ("background-color", "#064E3B"),
                        ("color", "#FEF3C7"),
                        ("font-weight", "bold"),
                        ("border", "1px solid #B8860B")
                    ]
                },
                {
                    "selector": "td",
                    "props": [
                        ("background-color", "#292524"),
                        ("color", "#FFFFFF"),
                        ("border", "1px solid #047857"),
                        ("padding", "10px")
                    ]
                }
            ])
        )

        st.dataframe(
            styled_history,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info(
            "No prediction history yet. Make your first prediction to see it here."
        )



# Analytics Dashboard Page
elif page == "Analytics Dashboard":

    st.divider()
    st.header("📊 Analytics Dashboard")

    if os.path.exists(HISTORY_PATH):
        analytics = pd.read_csv(HISTORY_PATH)

        if not analytics.empty:
            total_predictions = len(analytics)
            average_effort = analytics["Estimated Project Effort"].mean()
            highest_effort = analytics["Estimated Project Effort"].max()
            lowest_effort = analytics["Estimated Project Effort"].min()

            col1, col2 = st.columns(2)
            col3, col4 = st.columns(2)

            col1.metric("Total Predictions", total_predictions)
            col2.metric("Average Effort", f"{average_effort:,.2f}")
            col3.metric("Highest Effort", f"{highest_effort:,.2f}")
            col4.metric("Lowest Effort", f"{lowest_effort:,.2f}")

            st.subheader("📈 Prediction Trend")

            st.line_chart(
                analytics["Estimated Project Effort"]
            )

        else:
            st.info("No prediction data available.")

    else:
        st.info("Make your first prediction to view analytics.")


# About Project Page
elif page == "About Project":

    st.divider()
    st.header("ℹ️ About Project")

    st.subheader("IT Project Intelligence System")

    st.write(
        "Smart AI-Based Software Project Effort Estimation"
    )

    st.write(
        "This project uses Machine Learning to estimate "
        "software development effort based on project details."
    )

    st.write("**Machine Learning Algorithm:** XGBoost")
    st.write("**Dataset Records:** 120")
    st.write("**Input Features:** 61")
    st.write("**Technology:** Python, Pandas, Scikit-learn, XGBoost and Streamlit")