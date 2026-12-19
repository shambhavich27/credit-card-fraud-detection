# Credit Card Fraud Detection Using Machine Learning

A Machine Learning project focused on identifying fraudulent credit card transactions using classification algorithms and techniques for handling highly imbalanced datasets.

## Project Overview

Credit card fraud detection is a challenging classification problem because fraudulent transactions represent only a very small proportion of all transactions.

This project explores multiple Machine Learning algorithms to distinguish between legitimate and fraudulent transactions, compares their performance, and selects a model using validation-based evaluation.

## Objectives

- Perform Exploratory Data Analysis (EDA) on transaction data.
- Preprocess data and scale numerical features.
- Handle class imbalance using SMOTE.
- Train and compare multiple classification models.
- Optimise classification thresholds using validation data.
- Evaluate the final selected model on unseen test data.

## Technologies & Libraries

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Imbalanced-learn
- XGBoost
- Joblib
- Jupyter Notebook

## Machine Learning Algorithms

The following models were implemented and compared:

1. Logistic Regression
2. Random Forest
3. Decision Tree
4. XGBoost

## Methodology

1. **Data Exploration:** Examined transaction distributions, feature statistics, missing values and class imbalance.
2. **Data Preprocessing:** Separated features and target variables and scaled the Amount and Time features.
3. **Data Splitting:** Created stratified training, validation and test sets.
4. **Class Imbalance Handling:** Applied SMOTE exclusively to the training data.
5. **Model Training:** Trained four classification algorithms on the same resampled training data.
6. **Threshold Optimisation:** Selected classification thresholds using validation data.
7. **Model Evaluation:** Evaluated the selected model on the untouched test set.

## Model Comparison

| Model | Validation F1 | Test F1 |
|---|---:|---:|
| XGBoost | 0.8414 | 0.8128 |
| Random Forest | 0.8219 | 0.8168 |
| Logistic Regression | 0.7733 | 0.8241 |
| Decision Tree | 0.6087 | 0.6234 |

XGBoost was selected based on its highest validation F1-score.

---

## Project Visualisations

### 1. Model Performance Comparison
![Model Performance Comparison](PerformanceComparison.png)

### 2. Precision-Recall Curve
![Precision-Recall Curve](PrecisionRecall.png)

### 3. ROC Curve
![ROC Curve](ROCCurve.png)

### 4. XGBoost Model Results
![XGBoost Results](XGBoost.png)

---

## Model Results and Key Findings

XGBoost was selected as the final model based on its validation performance and evaluation on the unseen test dataset.

### Key Findings

- **Precision (85.39%):** 85.39% of the transactions predicted as fraudulent were actually fraudulent.
- **Recall (77.55%):** The model successfully identified 77.55% of all actual fraudulent transactions.
- **F1-Score (81.28%):** Indicates a balance between precision and recall.
- **ROC-AUC (98.13%):** Demonstrates the model's strong ability to distinguish between legitimate and fraudulent transactions.

### Conclusion

The XGBoost model achieved strong fraud-detection performance despite the highly imbalanced nature of the dataset. Its high precision indicates that most flagged transactions were genuinely fraudulent, while its recall shows that it identified a substantial proportion of actual fraud cases.

The results also highlight the importance of using multiple evaluation metrics rather than relying solely on accuracy when working with imbalanced classification problems.

## Final Model Performance — XGBoost

| Metric | Score |
|---|---:|
| Precision | 85.39% |
| Recall | 77.55% |
| F1-Score | 81.28% |
| ROC-AUC | 98.13% |

The model was evaluated using precision, recall, F1-score, ROC-AUC, Average Precision and confusion matrix analysis.



## Project Structure

```text
credit-card-fraud-detection/
│
├── CreditCardFraudDetectionProject.ipynb
├── credit_card_fraud_detection_model.pkl
└── README.md
```

## How to Run the Project

1. Clone or download this repository.
2. Install the required Python libraries.
3. Download the credit card transaction dataset.
4. Place the dataset in the appropriate location expected by the notebook.
5. Open the notebook using Jupyter Notebook or Google Colab.
6. Execute the cells sequentially.

### Installation

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost joblib
```

## Dataset

The project uses a credit card transaction dataset containing legitimate and fraudulent transactions.

The dataset is not included in this repository. Users must obtain the dataset separately and upload it before running the notebook.

## Future Scope

- Explore time-based validation to better reflect real-world fraud detection.
- Investigate cost-sensitive learning techniques.
- Improve model interpretability using explainable AI techniques.
- Develop an interactive fraud prediction interface.
- Explore deployment of the trained model.

## Author

**Shambhavi Chandra**

GitHub: [shambhavich27](https://github.com/shambhavich27)

---

*This project was developed as part of my learning journey in Machine Learning and applied data science.*
