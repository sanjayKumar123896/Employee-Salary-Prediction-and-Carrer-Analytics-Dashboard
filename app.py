    
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from tensorflow import keras

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Job Salary Prediction | ANN",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. PROJECT PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_FOLDER = PROJECT_ROOT / "models"
DATA_FOLDER = PROJECT_ROOT / "dataset" / "processed"
GRAPH_FOLDER = PROJECT_ROOT / "outputs" / "graphs"


# =====================================================
# 3. CUSTOM CSS
# =====================================================

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background-color: #ffffff;
    padding: 15px;
    border-radius: 10px;
    border: 1px solid #e0e5ec;
}

div.stButton > button {
    border-radius: 8px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. LOAD MODEL AND PREPROCESSOR
# =====================================================

@st.cache_resource
def load_model_files():

    model = keras.models.load_model(
        MODEL_FOLDER / "salary_prediction_model.keras"
    )

    preprocessor = joblib.load(
        MODEL_FOLDER / "salary_preprocessor.pkl"
    )

    input_columns = joblib.load(
        MODEL_FOLDER / "input_columns.pkl"
    )

    return model, preprocessor, input_columns


@st.cache_data
def load_dataset():

    return pd.read_csv(
        DATA_FOLDER / "cleaned_salary_data.csv"
    )


try:

    model, preprocessor, input_columns = load_model_files()
    salary_df = load_dataset()

    MODEL_READY = True

except Exception as error:

    MODEL_READY = False
    st.error(f"Unable to load project files: {error}")
    st.stop()


# =====================================================
# 5. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("💼 Job Salary Prediction")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Dataset Overview",
        "Salary Analysis",
        "Salary Prediction",
        "Data Visualization",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.markdown("---")

st.sidebar.success("ANN Model Loaded Successfully")

st.sidebar.caption(
    "Artificial Neural Network Based Salary Prediction"
)


# =====================================================
# 6. REUSABLE DATASET FILTERS
# =====================================================

def apply_filters(data, key_prefix="main"):

    filtered_data = data.copy()

    st.sidebar.subheader("🔍 Dataset Filters")

    filter_columns = {
        "Work Year": "work_year",
        "Experience Level": "experience_level",
        "Employment Type": "employment_type",
        "Company Size": "company_size",
        "Job Title": "job_title",
        "Company Location": "company_location",
        "Employee Residence": "employee_residence",
        "Remote Ratio": "remote_ratio"
    }

    for label, column in filter_columns.items():

        values = sorted(
            filtered_data[column].dropna().unique().tolist()
        )

        selected = st.sidebar.multiselect(
            label,
            options=values,
            default=values,
            key=f"{key_prefix}_{column}"
        )

        filtered_data = filtered_data[
            filtered_data[column].isin(selected)
        ]

    min_salary = float(data["salary_in_usd"].min())
    max_salary = float(data["salary_in_usd"].max())

    salary_range = st.sidebar.slider(
        "Salary Range (USD)",
        min_value=min_salary,
        max_value=max_salary,
        value=(min_salary, max_salary),
        step=1000.0,
        key=f"{key_prefix}_salary_range"
    )

    filtered_data = filtered_data[
        filtered_data["salary_in_usd"].between(
            salary_range[0],
            salary_range[1]
        )
    ]

    if st.sidebar.button(
        "Reset Filters",
        key=f"{key_prefix}_reset"
    ):

        st.rerun()

    return filtered_data


# =====================================================
# 7. REUSABLE KPI METRICS
# =====================================================

def show_metrics(data):

    if data.empty:

        st.warning("No records match the selected filters.")
        return

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        f"{len(data):,}"
    )

    col2.metric(
        "Average Salary",
        f"${data['salary_in_usd'].mean():,.0f}"
    )

    col3.metric(
        "Highest Salary",
        f"${data['salary_in_usd'].max():,.0f}"
    )

    col4.metric(
        "Lowest Salary",
        f"${data['salary_in_usd'].min():,.0f}"
    )


# =====================================================
# 8. REUSABLE GRAPH INSIGHTS
# =====================================================

def show_salary_insights(data):

    if data.empty:
        return

    st.subheader("💡 Automatic Data Insights")

    average_salary = data["salary_in_usd"].mean()

    median_salary = data["salary_in_usd"].median()

    highest_salary = data["salary_in_usd"].max()

    lowest_salary = data["salary_in_usd"].min()

    experience_salary = (
        data.groupby("experience_level")["salary_in_usd"]
        .mean()
        .sort_values(ascending=False)
    )

    company_salary = (
        data.groupby("company_size")["salary_in_usd"]
        .mean()
        .sort_values(ascending=False)
    )

    job_salary = (
        data.groupby("job_title")["salary_in_usd"]
        .mean()
        .sort_values(ascending=False)
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Salary Distribution**")

        st.write(
            f"The average salary is ${average_salary:,.2f}."
        )

        st.write(
            f"The median salary is ${median_salary:,.2f}."
        )

    with col2:

        st.markdown("**Salary Range**")

        st.write(
            f"The highest salary is ${highest_salary:,.2f}."
        )

        st.write(
            f"The lowest salary is ${lowest_salary:,.2f}."
        )

    if not experience_salary.empty:

        best_experience = experience_salary.index[0]

        st.write(
            f"**Experience Insight:** {best_experience} "
            f"has the highest average salary in the filtered dataset."
        )

    if not company_salary.empty:

        best_company = company_salary.index[0]

        st.write(
            f"**Company Size Insight:** {best_company} "
            f"companies have the highest average salary in the filtered dataset."
        )

    if not job_salary.empty:

        st.write(
            f"**Highest Paying Job Title:** {job_salary.index[0]}."
        )


# =====================================================
# 9. HOME PAGE
# =====================================================

if page == "Home":

    st.title("💼 Job Salary Prediction Using ANN")

    st.subheader(
        "Artificial Neural Network Based Salary Prediction System"
    )

    st.write("""
    This project uses an Artificial Neural Network (ANN)
    to estimate employee salaries based on job-related
    information and employment characteristics.
    """)

    st.markdown("---")

    show_metrics(salary_df)

    st.markdown("---")

    st.subheader("Project Highlights")

    col1, col2, col3 = st.columns(3)

    col1.info("📊 Data Analysis\n\nExplore salary patterns and trends.")

    col2.info("🧠 ANN Prediction\n\nPredict estimated employee salaries.")

    col3.info("📈 Model Evaluation\n\nUnderstand model performance.")

    st.markdown("---")

    st.subheader("Project Workflow")

    st.markdown("""
    1. Data Collection
    2. Data Cleaning
    3. Exploratory Data Analysis
    4. Feature Engineering
    5. Data Preprocessing
    6. ANN Model Development
    7. Model Training
    8. Model Evaluation
    9. Streamlit Dashboard
    """)


# =====================================================
# 10. DATASET OVERVIEW
# =====================================================

elif page == "Dataset Overview":

    st.title("📊 Dataset Overview")

    filtered_df = apply_filters(
        salary_df,
        "overview"
    )

    show_metrics(filtered_df)

    st.markdown("---")

    if not filtered_df.empty:

        st.subheader("Filtered Dataset")

        st.dataframe(
            filtered_df,
            use_container_width=True
        )

        st.subheader("Statistical Summary")

        st.dataframe(
            filtered_df.describe(include="all"),
            use_container_width=True
        )

    else:

        st.warning("No records found for the selected filters.")

    st.subheader("Dataset Information")

    info_df = pd.DataFrame({
        "Column": salary_df.columns,
        "Data Type": salary_df.dtypes.astype(str).values,
        "Missing Values": salary_df.isnull().sum().values
    })

    st.dataframe(
        info_df,
        use_container_width=True
    )


# =====================================================
# 11. SALARY ANALYSIS
# =====================================================

elif page == "Salary Analysis":

    st.title("📈 Salary Analysis Dashboard")

    filtered_df = apply_filters(
        salary_df,
        "analysis"
    )

    if not filtered_df.empty:

        show_metrics(filtered_df)

        st.markdown("---")

        show_salary_insights(filtered_df)

        st.markdown("---")

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Average Salary by Experience")

            experience_data = (
                filtered_df.groupby("experience_level")
                ["salary_in_usd"]
                .mean()
                .sort_values(ascending=False)
            )

            st.bar_chart(experience_data)

        with col2:

            st.subheader("Average Salary by Company Size")

            company_data = (
                filtered_df.groupby("company_size")
                ["salary_in_usd"]
                .mean()
                .sort_values(ascending=False)
            )

            st.bar_chart(company_data)

        st.subheader("Salary Distribution")

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.hist(
            filtered_df["salary_in_usd"],
            bins=30,
            edgecolor="black"
        )

        ax.set_title("Filtered Salary Distribution")

        ax.set_xlabel("Salary (USD)")

        ax.set_ylabel("Frequency")

        ax.grid(alpha=0.3)

        st.pyplot(fig)

        plt.close(fig)

        st.subheader("Top 10 Highest Paying Job Titles")

        top_jobs = (
            filtered_df.groupby("job_title")["salary_in_usd"]
            .mean()
            .sort_values(ascending=False)
            .head(10)
        )

        st.bar_chart(top_jobs)

        st.subheader("Top 10 Most Common Job Titles")

        common_jobs = (
            filtered_df["job_title"]
            .value_counts()
            .head(10)
        )

        st.bar_chart(common_jobs)

    else:

        st.warning("No data available for selected filters.")


# =====================================================
# 12. SALARY PREDICTION
# =====================================================

elif page == "Salary Prediction":

    st.title("💰 Employee Salary Prediction")

    st.write("""
    Enter the employee and job-related details to
    estimate the salary using the trained ANN model.
    """)

    with st.form("salary_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            work_year = st.selectbox(
                "Work Year",
                sorted(
                    salary_df["work_year"].dropna().unique(),
                    reverse=True
                )
            )

            experience_level = st.selectbox(
                "Experience Level",
                sorted(
                    salary_df["experience_level"].dropna().unique()
                )
            )

            employment_type = st.selectbox(
                "Employment Type",
                sorted(
                    salary_df["employment_type"].dropna().unique()
                )
            )

            job_title = st.selectbox(
                "Job Title",
                sorted(
                    salary_df["job_title"].dropna().unique()
                )
            )

        with col2:

            employee_residence = st.selectbox(
                "Employee Residence",
                sorted(
                    salary_df["employee_residence"].dropna().unique()
                )
            )

            remote_ratio = st.selectbox(
                "Remote Work Ratio",
                sorted(
                    salary_df["remote_ratio"].dropna().unique()
                )
            )

            company_location = st.selectbox(
                "Company Location",
                sorted(
                    salary_df["company_location"].dropna().unique()
                )
            )

            company_size = st.selectbox(
                "Company Size",
                sorted(
                    salary_df["company_size"].dropna().unique()
                )
            )

        predict_button = st.form_submit_button(
            "🔮 Predict Salary",
            use_container_width=True
        )

    if predict_button:

        input_data = pd.DataFrame([{
            "work_year": work_year,
            "experience_level": experience_level,
            "employment_type": employment_type,
            "job_title": job_title,
            "salary": np.nan,
            "salary_currency": np.nan,
            "employee_residence": employee_residence,
            "remote_ratio": remote_ratio,
            "company_location": company_location,
            "company_size": company_size
        }])

        try:

            # Keep only the features used during training
            input_data = input_data[input_columns]

            # Apply saved preprocessing
            processed_input = preprocessor.transform(
                input_data
            )

            processed_input = processed_input.astype("float32")

            # ANN prediction
            prediction = model.predict(
                processed_input,
                verbose=0
            )

            predicted_salary = float(
                prediction.flatten()[0]
            )

            st.markdown("---")

            st.subheader("Predicted Salary Result")

            st.success(
                f"Estimated Annual Salary: ${predicted_salary:,.2f} USD"
            )

            st.caption(
                "This is a model-based estimate, not a guaranteed salary."
            )

        except Exception as error:

            st.error(f"Prediction failed: {error}")


# =====================================================
# 13. DATA VISUALIZATION
# =====================================================

elif page == "Data Visualization":

    st.title("📊 Data Visualization and Graph Insights")

    filtered_df = apply_filters(
        salary_df,
        "visualization"
    )

    if not filtered_df.empty:

        show_metrics(filtered_df)

        st.markdown("---")

        show_salary_insights(filtered_df)

        st.markdown("---")

        st.subheader("Saved Project Graphs")

        graph_files = {
            "Salary Distribution": "salary_distribution.png",
            "Average Salary by Experience": "avg_salary_by_experience.png",
            "Average Salary by Company Size": "avg_salary_by_company_size.png",
            "Correlation Heatmap": "correlation_heatmap.png",
            "Top 10 Highest Paying Jobs": "top_10_highest_paying_jobs.png",
            "Top 10 Common Job Titles": "top_10_common_job_titles.png",
            "ANN Training Loss": "ann_training_loss.png",
            "ANN Training MAE": "ann_training_mae.png",
            "Actual vs Predicted Salary": "actual_vs_predicted.png",
            "Residual Plot": "residual_plot.png",
            "Residual Distribution": "residual_distribution.png",
            "Log Salary Distribution": "log_transformed_salary_distribution.png",
            "Experimental ANN Training Loss": "improved_ann_training_loss_experiment.png"
        }

        for title, filename in graph_files.items():

            image_path = GRAPH_FOLDER / filename

            if image_path.exists():

                with st.expander(title):

                    st.image(
                        str(image_path),
                        use_container_width=True
                    )

            else:

                st.warning(
                    f"Saved graph not found: {filename}"
                )

    else:

        st.warning("No records match the selected filters.")


# =====================================================
# 14. MODEL PERFORMANCE
# =====================================================

elif page == "Model Performance":

    st.title("🧠 ANN Model Performance")

    st.write("""
    The following evaluation metrics are based on the
    original ANN model tested on the held-out test dataset.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "MAE",
        "$35,189.54"
    )

    col2.metric(
        "RMSE",
        "$56,312.06"
    )

    col3.metric(
        "R² Score",
        "0.34"
    )

    st.markdown("---")

    st.subheader("Model Evaluation Insights")

    st.markdown("""
    **Mean Absolute Error (MAE)**

    The average absolute difference between actual and
    predicted salaries is approximately $35,189.54.

    **Root Mean Squared Error (RMSE)**

    RMSE is approximately $56,312.06. Larger prediction
    errors have a greater effect on this metric.

    **R² Score**

    The model explains approximately 34% of the salary
    variation in the test dataset.

    **Overall Observation**

    The original ANN performed better than the
    mean-prediction baseline, but its predictions still
    have substantial errors.
    """)

    st.info(
        "These are test-set evaluation results, not live "
        "performance metrics recalculated from dashboard inputs."
    )

    st.subheader("Model Evaluation Graphs")

    evaluation_graphs = [
        "ann_training_loss.png",
        "ann_training_mae.png",
        "actual_vs_predicted.png",
        "residual_plot.png",
        "residual_distribution.png"
    ]

    for filename in evaluation_graphs:

        image_path = GRAPH_FOLDER / filename

        if image_path.exists():

            st.image(
                str(image_path),
                caption=filename.replace(".png", "").replace("_", " ").title(),
                use_container_width=True
            )


# =====================================================
# 15. ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.title("ℹ️ About the Project")

    st.subheader("Project Title")

    st.write(
        "Job Salary Prediction Using Artificial Neural Networks"
    )

    st.subheader("Project Objective")

    st.write("""
    The objective of this project is to predict employee
    salaries using job-related features and an Artificial
    Neural Network model.
    """)

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - NumPy
    - Pandas
    - Matplotlib
    - Scikit-learn
    - TensorFlow
    - Keras
    - Streamlit
    """)

    st.subheader("Machine Learning Workflow")

    st.markdown("""
    1. Data Collection
    2. Data Cleaning
    3. Exploratory Data Analysis
    4. Feature Engineering
    5. One-Hot Encoding and Standardization
    6. ANN Model Development
    7. Model Training
    8. Model Evaluation
    9. Dashboard Development
    """)

    st.subheader("Final Model")

    st.write("""
    The original ANN model was selected after comparing
    its evaluation results with the experimental
    log-transformed target model.
    """)

    st.success("Thank you for visiting the project dashboard!")


# =====================================================
# 16. FOOTER
# =====================================================

st.markdown("---")

st.markdown(
    "<center>Job Salary Prediction Using ANN | "
    "Python • TensorFlow • Keras • Streamlit</center>",
    unsafe_allow_html=True
)
