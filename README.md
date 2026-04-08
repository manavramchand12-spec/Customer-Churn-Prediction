# Customer Churn Prediction

A machine learning project that predicts customer churn for telecommunications companies using a Random Forest classifier. Includes a Streamlit web application for interactive predictions.

## 🎯 Overview

This project analyzes customer behavior patterns and builds a predictive model to identify customers at risk of churning. The model achieves high accuracy using customer features such as tenure, contract type, internet service, and support services. An intuitive web interface allows users to input customer information and receive real-time churn predictions.

## ✨ Features

- **Data Preprocessing**: Automated cleaning and feature engineering from raw Excel data
- **Machine Learning Model**: Random Forest classifier with optimized hyperparameters
- **Interactive Web App**: Streamlit interface for making predictions
- **Model Evaluation**: Comprehensive metrics including accuracy, confusion matrix, and classification reports
- **Scalable Architecture**: Modular code structure for easy maintenance and extension

## 📊 Dataset

**Source**: Telco Customer Churn Dataset

**Features**:
- Customer demographics (partner, dependents, senior citizen status)
- Account information (tenure, contract type, monthly charges, total charges)
- Services (internet service, tech support, online security, etc.)
- Target variable: Churn (Yes/No)

**Data Cleaning**:
- Converts column names to lowercase
- Handles missing values in total charges
- Removes irrelevant columns (latitude, longitude, churn score, CLTV, etc.)
- Final dataset: Processed and ready for modeling

## 📁 Project Structure

```
Customer-Churn-Prediction/
├── app/
│   └── app.py                          # Streamlit web application
├── data/
│   ├── raw/
│   │   └── Telco_customer_churn.xlsx   # Original dataset
│   └── processed/
│       └── clean_customer_churn.csv    # Cleaned dataset
├── src/
│   ├── data_preprocessing.py           # Data loading and cleaning
│   ├── train_model.py                  # Model training and feature preparation
│   └── evaluate_model.py               # Model evaluation metrics
├── models/
│   ├── churn_model.pkl                 # Trained Random Forest model
│   ├── scaler.pkl                      # Feature scaler
│   ├── encoders.pkl                    # Label encoders for categorical features
│   └── feature_columns.pkl             # Feature column names
├── notebooks/
│   └── churn_analysis.ipynb           # Exploratory data analysis
└── README.md
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip or conda package manager

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/Customer-Churn-Prediction.git
   cd Customer-Churn-Prediction
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install pandas scikit-learn streamlit joblib openpyxl
   ```

## 💻 Usage

### 1. Preprocessing the Data

Run the data preprocessing script to clean the raw data:

```bash
python src/data_preprocessing.py
```

This will:
- Load the raw Excel file from `data/raw/`
- Clean and process the data
- Save the processed CSV to `data/processed/`

### 2. Training the Model

Train the Random Forest model:

```bash
python src/train_model.py
```

This will:
- Load the processed data
- Prepare features (encode categorical variables, scale features)
- Train the Random Forest classifier
- Save the model, scaler, encoders, and feature columns to the `models/` directory

### 3. Evaluating the Model

Evaluate the model performance:

```bash
python src/evaluate_model.py
```

This will display:
- Accuracy score
- Confusion matrix
- Classification report (precision, recall, F1-score)

### 4. Running the Web Application

Launch the Streamlit app for interactive predictions:

```bash
streamlit run app/app.py
```

Then open your browser and navigate to `http://localhost:8501`

**Using the App**:
- Enter customer information (tenure, monthly charges, contract type, services, etc.)
- Click "Predict Churn" to see if the customer is likely to churn
- Green checkmark (✅) = Customer likely to stay
- Red warning (⚠) = Customer likely to churn

## 🤖 Model Details

**Algorithm**: Random Forest Classifier

**Hyperparameters**:
- `n_estimators`: 200 (number of trees)
- `max_depth`: 10 (maximum tree depth)
- `random_state`: 42 (reproducibility)

**Feature Preprocessing**:
- **Scaling**: StandardScaler for numerical features
- **Encoding**: LabelEncoder for categorical variables
- **Feature Selection**: Drops irrelevant columns (count, zip code)

**Train-Test Split**: 80-20 split with random state 42

## 📈 Expected Performance

The model achieves high accuracy on customer churn prediction with:
- Strong precision and recall for both churn and non-churn classes
- Balanced performance across different customer segments
- Reliable predictions for business decision-making

## 🔍 Exploratory Data Analysis

See [notebooks/churn_analysis.ipynb](notebooks/churn_analysis.ipynb) for detailed EDA including:
- Data distribution analysis
- Correlation analysis
- Customer segmentation insights
- Feature importance




