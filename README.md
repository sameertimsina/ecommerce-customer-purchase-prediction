# E-commerce Customer Purchase Prediction

## 1. Project Overview

This project focuses on predicting whether an e-commerce customer is likely to complete a purchase based on demographic information, browsing behaviour, purchase history and customer engagement.

A Logistic Regression model was developed to identify potential purchasing customers and support data-driven marketing, customer segmentation and conversion optimization.

The project demonstrates an end-to-end machine learning workflow, from exploratory data analysis to model evaluation and prediction.

## 2. Project Objectives

- Understand customer behaviour through exploratory data analysis.
- Identify and handle missing values and outliers.
- Prepare numerical and categorical features for machine learning.
- Develop a Logistic Regression classification model.
- Evaluate model performance using classification metrics.
- Predict purchase outcomes and probabilities for new customers.

## 3. Dataset Overview

| Attribute | Details |
|---|---:|
| Total Records | 10,000 |
| Total Columns | 19 |
| Unique Customers | 10,000 |
| Purchasing Customers | 6,480 |
| Non-Purchasing Customers | 3,520 |
| Purchase Rate | 64.80% |
| Training Records | 8,000 |
| Testing Records | 2,000 |

### Target Variable

The target variable is `Purchase`, representing a binary classification problem:

- `0` — No Purchase
- `1` — Purchase

### Feature Categories

- Customer demographics
- Website browsing behaviour
- Shopping cart activity
- Previous purchase history
- Customer engagement
- Traffic source
- Membership type
- Device type
- Payment method

## 4. Exploratory Data Analysis

Exploratory data analysis was performed to understand the dataset structure, customer characteristics, feature distributions and purchase behaviour.

The analysis included:

- Dataset structure and statistical summary.
- Missing value identification.
- Duplicate record verification.
- Numerical and categorical feature analysis.
- Target variable distribution.
- Customer behaviour analysis.

The target distribution revealed that 64.80% of customers completed a purchase, while 35.20% did not.

## 5. Data Preprocessing

### Missing Value Treatment

- Numerical missing values were handled using median imputation.
- Categorical missing values were handled using most frequent imputation.

![Missing Values](reports/figures/preprocessing%20missing%20values%20in%20training%20dataset.png)

### Outlier Treatment

The Interquartile Range (IQR) method was used to identify and cap numerical outliers.

The lower and upper boundaries were calculated as:

- IQR = Q3 - Q1
- Lower Bound = Q1 - 1.5 × IQR
- Upper Bound = Q3 + 1.5 × IQR

#### Before Outlier Treatment

![Before Outlier Treatment](reports/figures/before%20outlier.png)

#### After Outlier Treatment

![After Outlier Treatment](reports/figures/after%20outlier.png)

### Feature Engineering and Transformation

- Removed Customer_ID from predictive features.
- Separated independent features and target variable.
- Applied StandardScaler to numerical features.
- Applied OneHotEncoder to categorical features.
- Performed a stratified 80:20 train-test split.

All preprocessing components were fitted exclusively on the training dataset and subsequently applied to the testing dataset to prevent preprocessing-related data leakage.

## 6. Model Development

Logistic Regression was selected as the baseline classification algorithm because of its interpretability, computational efficiency and suitability for binary classification problems.

### Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | Logistic Regression |
| Maximum Iterations | 1000 |
| Random State | 42 |
| Training Split | 80% |
| Testing Split | 20% |

The trained model and fitted preprocessing components were saved using Joblib for subsequent evaluation and prediction.

### Training vs Testing Accuracy

![Training vs Testing Accuracy](reports/figures/training%20vs%20testing.png)

The model achieved a training accuracy of 70.16% and a testing accuracy of 70.25%.

The difference of approximately 0.09 percentage points suggests consistent performance across the training and testing datasets.

### Feature Importance

![Feature Importance](reports/figures/feature%20importance.png)

Logistic Regression coefficients were analyzed to understand the direction and relative magnitude of feature contributions to purchase predictions.

## 7. Model Evaluation

The model was evaluated using multiple classification metrics to assess its predictive performance.

| Metric | Score |
|---|---:|
| Training Accuracy | 70.16% |
| Testing Accuracy | 70.25% |
| Precision | 72.54% |
| Recall | 87.04% |
| F1 Score | 79.13% |
| ROC-AUC | 0.7400 |
| Majority Class Baseline | 64.80% |

### Model Performance

![Model Performance](reports/figures/logistic%20regression.png)

### Evaluation Metric Definitions

- Accuracy = (TP + TN) / (TP + TN + FP + FN)
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)
- F1 Score = 2 × (Precision × Recall) / (Precision + Recall)
- ROC-AUC = Area under the Receiver Operating Characteristic curve.

### Confusion Matrix

![Confusion Matrix](reports/figures/confusion%20matrix.png)

The model correctly classified 1,405 out of 2,000 testing records.

It demonstrated strong recall for purchasing customers but comparatively lower recall for non-purchasing customers.

### Classification Report

| Class | Precision | Recall | F1 Score | Support |
|---|---:|---:|---:|---:|
| No Purchase | 0.62 | 0.39 | 0.48 | 704 |
| Purchase | 0.73 | 0.87 | 0.79 | 1296 |
| Macro Average | 0.67 | 0.63 | 0.64 | 2000 |
| Weighted Average | 0.69 | 0.70 | 0.68 | 2000 |

### ROC Curve

![ROC Curve](reports/figures/ROC%20curve.png)

The ROC-AUC score of approximately 0.74 indicates reasonable discrimination between purchasing and non-purchasing customers.

## 8. New Customer Purchase Prediction

The trained Logistic Regression model was used to predict purchase outcomes for sample customers.

The saved preprocessing components were applied to the new customer records to ensure consistency with the training data.

The prediction workflow generates:

- Predicted purchase class.
- Purchase probability.
- Customer purchase likelihood.

![Customer Purchase Probability](reports/figures/purchase%20probability.png)

## 9. Key Findings

1. Approximately 64.80% of customers completed a purchase, indicating a moderately imbalanced target distribution.

2. The model achieved a testing accuracy of 70.25%, outperforming the majority-class baseline by 5.45 percentage points.

3. The model successfully identified 87.04% of actual purchasing customers, demonstrating strong purchase-class recall.

4. The training-testing accuracy gap was approximately 0.09 percentage points, suggesting no substantial overfitting based on this comparison.

5. The model identified only approximately 39% of non-purchasing customers, highlighting an opportunity for improving classification performance.

## 10. Business Recommendations

- Use predicted purchase probabilities to prioritize potential customers for targeted marketing campaigns.

- Explore classification threshold optimization to reduce false-positive predictions and unnecessary promotional expenditure.

- Compare alternative machine learning algorithms to improve purchase prediction and customer segmentation.

## 11. Project Structure

```text
ecommerce-customer-purchase-prediction/
│
├── data/
│   ├── raw/
│   │   └── Ecommerce_Purchase_Prediction_DataSet.csv
│   └── processed/
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       └── y_test.csv
│
├── notebooks/
│   ├── 01_data_understanding_eda.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_logistic_regression.ipynb
│   └── 04_model_evaluation_prediction.ipynb
│
├── models/
│   ├── logistic_regression.joblib
│   └── preprocessing_objects.joblib
│
├── reports/
│   ├── figures/
│   ├── model_evaluation.csv
│   └── customer_predictions.csv
│
├── .gitignore
├── requirements.txt
└── README.md
```

## 12. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning |
| Joblib | Model serialization |
| Jupyter Notebook | Development and experimentation |
| Visual Studio Code | Development environment |
| Git and GitHub | Version control |

## 13. How to Run the Project

### Clone the Repository

```bash
git clone https://github.com/sameertimsina/ecommerce-customer-purchase-prediction.git
```

### Navigate to the Project Directory

```bash
cd ecommerce-customer-purchase-prediction
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

### Activate the Virtual Environment (Windows PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Execute the Notebooks

Open the project using Visual Studio Code and run the notebooks sequentially:

1. Data Understanding and Exploratory Data Analysis
2. Data Preprocessing
3. Logistic Regression
4. Model Evaluation and Prediction

The processed datasets, trained model, preprocessing components and evaluation reports are generated through the notebook execution workflow.

## 14. Limitations

- The model has limited ability to identify non-purchasing customers.
- Model evaluation is based on a single stratified train-test split.
- Logistic Regression may not fully capture complex nonlinear relationships.
- Checkout-related feature availability must be verified at the intended prediction time to rule out potential target leakage.
- Performance on external or future customer datasets has not been validated.

## 15. Future Improvements

- Implement Random Forest and XGBoost classification models.
- Perform cross-validation and hyperparameter tuning.
- Explore classification threshold optimization.
- Evaluate probability calibration.
- Improve non-purchase classification performance.
- Develop an interactive prediction application using Streamlit.

## 16. Conclusion

This project demonstrates a complete machine learning workflow for e-commerce customer purchase prediction.

The Logistic Regression model achieved 70.25% testing accuracy, 87.04% recall, 79.13% F1-score and a ROC-AUC score of approximately 0.74.

Although improvements are required in identifying non-purchasing customers, the model provides a reasonable baseline for further development and potential applications in customer behaviour analytics and targeted marketing.

## Author

**Sameer Timsina**

M.Sc. Data Science

GitHub: [sameertimsina](https://github.com/sameertimsina)
