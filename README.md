# Job Salary Prediction Using Artificial Neural Networks (ANN)

## 1. Project Description

Job Salary Prediction Using Artificial Neural Networks (ANN) is a machine learning and deep learning project developed to predict employee salaries based on various job-related features.

The project uses an Artificial Neural Network (ANN) built with TensorFlow and Keras to estimate employee salaries in US Dollars (USD).

The dataset contains information such as work year, experience level, employment type, job title, employee residence, remote work ratio, company location, and company size.

A Streamlit web application is developed to provide an interactive dashboard where users can explore salary data, visualize salary trends, apply filters, and predict estimated employee salaries.

## 2. Project Objectives

- To collect and analyse employee salary data.
- To perform data cleaning and exploratory data analysis.
- To preprocess categorical and numerical features.
- To develop an Artificial Neural Network model for salary prediction.
- To evaluate the trained model using regression metrics.
- To develop an interactive dashboard using Streamlit.

## 3. Features

- **Data Collection:** Collect and use employee salary information from a salary dataset.
- **Data Cleaning:** Handle missing values, duplicate records, and unnecessary columns.
- **Exploratory Data Analysis:** Analyse salary distributions, experience levels, company sizes, and job titles.
- **Data Visualization:** Display salary trends using interactive charts and saved graphs.
- **Interactive Filters:** Filter salary records based on work year, experience level, employment type, job title, company size, company location, employee residence, remote ratio, and salary range.
- **ANN Model Development:** Build and train an Artificial Neural Network using TensorFlow and Keras.
- **Salary Prediction:** Predict estimated employee salaries based on user-provided job details.
- **Model Evaluation:** Evaluate the model using MAE, MSE, RMSE, and R² score.
- **Dashboard:** Provide a user-friendly interface using Streamlit.

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| NumPy | Numerical operations |
| Pandas | Data manipulation and analysis |
| Matplotlib | Data visualization |
| Scikit-learn | Data preprocessing and evaluation |
| TensorFlow | Deep learning framework |
| Keras | Artificial Neural Network development |
| Streamlit | Interactive web application |
| Joblib | Saving and loading preprocessing objects |
| Jupyter Notebook | Model development and experimentation |
| Visual Studio Code | Project development environment |

## 5. Machine Learning Workflow

1. Data Collection
2. Data Cleaning
3. Exploratory Data Analysis (EDA)
4. Feature Engineering
5. Data Preprocessing
6. One-Hot Encoding and Feature Scaling
7. Train-Test Splitting
8. ANN Model Building
9. Model Training
10. Model Evaluation
11. Streamlit Dashboard Development
12. Salary Prediction

## 6. Project Structure

```text
Job_Salary_Prediction_ANN/
│
├── dataset/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── data_collection.ipynb
│   ├── data_cleaning_and_EDA.ipynb
│   ├── feature_engineering.ipynb
│   ├── ANN_model_training.ipynb
│   └── model_evaluation.ipynb
│
├── models/
│   ├── salary_prediction_model.keras
│   ├── salary_preprocessor.pkl
│   └── input_columns.pkl
│
├── outputs/
│   └── graphs/
│
├── app.py
├── requirements.txt
└── README.md
```

## 7. How to Run the Project

### Step 1: Clone or Download the Project

Download the project folder to your local computer.

### Step 2: Open the Project

Open the project folder in Visual Studio Code.

### Step 3: Create and Activate a Virtual Environment (if needed)

For Windows:

```bash
python -m venv venv
```

Activate the environment:

```bash
venv\Scripts\activate
```

If you already have the project environment, activate and reuse it instead.

### Step 4: Install Required Libraries

Run the following command in the terminal:

```bash
python -m pip install -r requirements.txt
```

### Step 5: Verify Project Files

Ensure the following files are available:

- `dataset/processed/cleaned_salary_data.csv`
- `models/salary_prediction_model.keras`
- `models/salary_preprocessor.pkl`
- `models/input_columns.pkl`

### Step 6: Run the Streamlit Application

Execute:

```bash
streamlit run app.py
```

### Step 7: Access the Dashboard

The Streamlit application will open in your default web browser.

If it does not open automatically, visit:

```text
http://localhost:8501
```

## 8. Model Evaluation

The final selected ANN model was evaluated using the test dataset.

| Evaluation Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 35,189.54 |
| Mean Squared Error (MSE) | 3,171,047,680 |
| Root Mean Squared Error (RMSE) | 56,312.06 |
| R² Score | 0.34 |

**Model Observation:**

The ANN model achieved an R² score of approximately 0.34, explaining around 34% of the salary variation in the test dataset. The model performed better than the mean-prediction baseline, although prediction errors remain substantial.

## 9. Expected Output

The completed application provides:

- Employee salary prediction in USD.
- Interactive dataset filters.
- Salary analysis and visualizations.
- Automatic data insights.
- ANN model performance evaluation.
- User-friendly Streamlit dashboard.

## 10. Conclusion

The Job Salary Prediction Using Artificial Neural Networks project demonstrates the application of deep learning techniques to employee salary estimation.

The project combines data preprocessing, exploratory data analysis, Artificial Neural Networks, model evaluation, and interactive dashboard development.

It provides an interactive platform for exploring salary information and generating estimated employee salary predictions based on job-related features.

---

**Project Title:** Job Salary Prediction Using Artificial Neural Networks (ANN)

**Developed Using:** Python, TensorFlow, Keras, Scikit-learn and Streamlit.
