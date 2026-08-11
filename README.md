# Credit Card Default Prediction Model

## Project Title

**Credit Card Default Prediction Using Machine Learning**

**Name:** Gautham Rajesh  
**Organization:** Entri Elevate  
**Project Type:** Binary Classification

---

## Objective

The objective of this project is to develop a machine learning model that predicts whether a credit card customer is likely to default on their next payment. Multiple classification algorithms are trained and evaluated to identify the model with the best overall predictive performance.

---

## Dataset Used

**Dataset Name:** Default of Credit Card Clients

**Source:** UCI Machine Learning Repository

**Original Source:**  
https://archive.ics.uci.edu/dataset/350/defaultofcreditcardclients

The dataset contains 30,000 customer records and 23 explanatory features. It includes demographic information, credit limits, repayment history, bill amounts and previous payment amounts. The target variable is `default payment next month`, where **0 represents no default and 1 represents default**.

### Main Features

- `LIMIT_BAL` – Amount of given credit
- `SEX` – Gender
- `EDUCATION` – Education level
- `MARRIAGE` – Marital status
- `AGE` – Customer age
- `PAY_0` to `PAY_6` – Repayment status over previous months
- `BILL_AMT1` to `BILL_AMT6` – Previous bill statement amounts
- `PAY_AMT1` to `PAY_AMT6` – Previous payment amounts

---

## Data Preprocessing

The dataset was examined for data quality issues before modelling. Exploratory analysis was performed to understand the distributions, categorical variables, repayment behaviour, target-class distribution and potential outliers.

Categorical variables were appropriately encoded, numerical features were prepared for modelling, and feature scaling was applied where required, particularly for Logistic Regression and K-Nearest Neighbors.

---

## Exploratory Data Analysis

The project used several visualisations to understand the dataset, including:

- Target/default distribution
- Customer age distribution
- Gender distribution
- Education-level distribution
- Marital-status distribution
- Credit-limit distribution
- Repayment-status distributions (`PAY_0`–`PAY_6`)
- Boxplots
- Age versus default
- Credit limit versus default

The analysis showed that the dataset is imbalanced, with substantially more customers who did not default than customers who defaulted. Repayment-status variables were strongly concentrated around 0, while credit limits showed a right-skewed distribution with several high-value observations.

---

## Models Used

### 1. Logistic Regression

Logistic Regression was used as a baseline classification model because it is simple, interpretable and effective for binary classification problems.

### 2. Decision Tree

Decision Tree was selected because it can model non-linear relationships and provides an interpretable tree-based structure for classification.

### 3. Random Forest

Random Forest was used because it combines multiple decision trees and can capture complex relationships in the data while generally providing more robust predictions than a single decision tree.

### 4. K-Nearest Neighbors (KNN)

KNN was used as a distance-based classification method to provide a comparison with linear and tree-based approaches. Feature scaling was applied before training the KNN model.

---

## Model Evaluation

The models were evaluated using the following classification metrics:

- Accuracy
- Precision
- Recall
- F1 Score

Because the target variable is imbalanced, F1 Score and Recall were considered alongside accuracy rather than relying on accuracy alone.

### Model Performance

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| **Random Forest** | **81.23%** | **63.10%** | **36.47%** | **46.23%** |
| Logistic Regression | 80.77% | 68.68% | 23.96% | 35.53% |
| KNN | 79.28% | 54.87% | 35.66% | 43.22% |
| Decision Tree | 71.77% | 37.35% | 40.84% | 39.02% |

---

## Key Results

The **Random Forest classifier performed best overall**, achieving approximately **81.23% accuracy** and the highest **F1 Score of 46.23%** among the models tested. It achieved a recall of approximately **36.47%** and precision of **63.10%**.

Logistic Regression achieved a similar accuracy of **80.77%** and a higher precision of **68.68%**, but its recall and F1 Score were substantially lower. Therefore, **Random Forest was selected as the final model** because it provided the strongest overall balance of the evaluation metrics.

**Note:** AUC/ROC was not calculated in the current implementation, so no AUC value is reported.

---

## Final Model

The selected Random Forest model was saved using `joblib` so that it can be reused for prediction without retraining.

The model predicts:

- **0 – No Default:** Customer is not predicted to default on the next payment.
- **1 – Default:** Customer is predicted to default on the next payment.

---

## Model Deployment

The trained model was prepared for deployment using **Flask**. A Python application loads the saved model and uses customer information to generate a default prediction.

The project can subsequently be containerised using **Docker** to provide a reproducible deployment environment.

---

## Limitations

- The target variable is imbalanced, with fewer default cases than non-default cases.
- The current model has relatively modest recall for identifying defaulting customers.
- The dataset represents credit card customers from Taiwan and may not generalise directly to other populations or financial markets.
- AUC/ROC was not included in the current evaluation.
- The models could potentially be improved through systematic hyperparameter tuning and class-imbalance techniques.

---

## Future Work

- Apply SMOTE or class weighting to address class imbalance.
- Perform systematic hyperparameter tuning using cross-validation.
- Evaluate ROC-AUC and Precision-Recall AUC.
- Explore Gradient Boosting, AdaBoost and other ensemble models.
- Investigate feature importance and SHAP for model explainability.
- Retrain the model using newer and more diverse customer data.
- Improve the Flask application and complete Docker-based deployment.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Flask
- Docker
- Jupyter Notebook

---

## Conclusion

This project demonstrates the use of machine learning for predicting credit card payment default. After comparing four classification algorithms, **Random Forest was selected as the final model**, providing the strongest overall performance with an accuracy of **81.23%** and an F1 Score of **46.23%**.
