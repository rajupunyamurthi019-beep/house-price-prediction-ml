# House Price Prediction Using Machine Learning

## 🚀 Live Demo

Want to try the House Price Prediction application? Click the link below to explore and use it.

[🏠 Try the Live Application](https://house-price-prediction-ml-xh8gowp5zhnmdtebv5hfsx.streamlit.app/)


## 1. Project Overview

This project focuses on building a supervised Machine Learning regression model to predict house prices based on property-related features.

The project follows an end-to-end Machine Learning workflow, including data cleaning, exploratory data analysis (EDA), preprocessing, model training, evaluation, model selection, and deployment using Streamlit.

## 2. Project Objective

The main objectives are:

- Analyze housing data to understand important patterns and relationships.
- Clean and prepare the dataset for Machine Learning.
- Apply suitable preprocessing techniques to numerical and categorical features.
- Train and compare multiple regression algorithms.
- Evaluate model performance using regression metrics.
- Save the best-performing model using Joblib.
- Develop an interactive web application using Streamlit.

## 3. Dataset Description

**Dataset file:** `housing_price_dataset.csv`

**Dataset location:** `data/raw/`

The dataset contains the following columns:

| Column | Description | Type |
|---|---|---|
| SquareFeet | Area of the house in square feet | Numerical |
| Bedrooms | Number of bedrooms | Numerical |
| Bathrooms | Number of bathrooms | Numerical |
| Neighborhood | Location category of the house | Categorical |
| YearBuilt | Year the house was constructed | Numerical |
| Price | House selling price (Target) | Numerical |

**Target variable:** `Price`

**Input features:** `SquareFeet`, `Bedrooms`, `Bathrooms`, `Neighborhood`, `YearBuilt`.

## 4. Repository Structure

```text
house_price_prediction/
│
├── data/
│   ├── raw/
│   │   └── housing_price_dataset.csv
│   │
│   └── processed/
│       └── cleaned_housing_data.csv
│
├── notebooks/
│   └── 01_house_price_eda.ipynb
│
├── src/
│   ├── train.py
│   └── predict.py
│
├── models/
│   └── house_price_model.joblib
│
├── reports/
│   ├── model_comparison.csv
│   ├── model_metrics.json
│   └── test_predictions.csv
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 5. Technologies and Libraries

- Python
- Pandas – Data manipulation and analysis
- NumPy – Numerical computations
- Matplotlib – Data visualization
- Seaborn – Statistical visualization
- Scikit-learn – Machine Learning and preprocessing
- Joblib – Saving and loading trained models
- Streamlit – Interactive web application
- Jupyter Notebook – Exploratory Data Analysis

## 6. Data Preprocessing

The following preprocessing techniques are used:

### Data Cleaning
- Convert numerical columns into appropriate numeric data types.
- Remove records with missing or non-positive target prices.
- Remove duplicate records.
- Handle missing feature values using imputers.

### Numerical Feature Processing
- Median Imputation
- Standard Scaling

### Categorical Feature Processing
- Most Frequent Imputation
- One-Hot Encoding

### Feature and Target Separation

- `X`: Input features
- `y`: Target variable (`Price`)

### Train-Test Split

The dataset is divided into:

- 80% Training Data
- 20% Testing Data

Preprocessing is fitted only on the training data to prevent data leakage.

## 7. Machine Learning Algorithms

Three regression algorithms are trained and compared:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

The best-performing model is selected based on the lowest Root Mean Squared Error (RMSE).

## 8. Model Evaluation

The following regression evaluation metrics are used:

| Metric | Purpose |
|---|---|
| MAE | Measures average absolute prediction error |
| RMSE | Measures prediction error while penalizing larger errors |
| R² Score | Measures how much variation in the target is explained by the model |

The comparison results are saved in:

- `reports/model_comparison.csv`
- `reports/model_metrics.json`
- `reports/test_predictions.csv`

## 9. Model Saving

The selected trained model and its preprocessing pipeline are saved using Joblib:

```text
models/house_price_model.joblib
```

This allows the same preprocessing steps to be reused when making predictions on new house details.

## 10. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone <your-github-repository-url>
cd house_price_prediction
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 3: Activate the Virtual Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

## 11. Model Training

Run the following command from the main project directory:

```bash
python src/train.py
```

This script performs:

1. Dataset loading and cleaning.
2. Feature and target separation.
3. Train-test splitting.
4. Feature preprocessing.
5. Training three regression models.
6. Model evaluation and comparison.
7. Best-model selection.
8. Saving the trained model and reports.

## 12. Making Predictions

After successful model training, the saved model can be loaded using Joblib to predict house prices for new property details.

Prediction script:

```bash
python src/predict.py
```

## 13. Running the Streamlit Application

Start the interactive application using:

```bash
streamlit run app.py
```

The application allows users to enter property details and obtain an estimated house price.

## 14. Future Improvements

- Hyperparameter tuning using GridSearchCV or RandomizedSearchCV.
- Feature engineering and feature selection.
- Cross-validation.
- Experiment with additional regression algorithms.
- Improve model performance.
- Deploy the application online.
  

## 15. Author

**Raju Punyamurthi**

Machine Learning Project – House Price Prediction
