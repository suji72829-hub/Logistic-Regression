# AI & ML Internship - Task 4: Classification with Logistic Regression

## Objective
Build a binary classification model using Logistic Regression to predict whether a breast tumor is Malignant or Benign.

## Dataset
Breast Cancer Wisconsin Dataset
- Total Samples: 569
- Features: 30
- Target: diagnosis
- Malignant = 1
- Benign = 0

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Matplotlib

## Implementation
1. Data Loading and Preprocessing
2. Train-Test Split
3. Feature Standardization
4. Logistic Regression Model Training
5. Confusion Matrix
6. Precision and Recall
7. ROC-AUC Evaluation
8. Classification Threshold Tuning
9. Sigmoid Function Explanation

## Model Results
- Training Accuracy: 98.68%
- Testing Accuracy: 96.49%
- ROC-AUC Score: 0.9960
- Best Tested Threshold: 0.3
- Accuracy at Threshold 0.3: 98.25%

## Visualizations
- Confusion Matrix
- ROC Curve

## How to Run

```bash
pip install pandas scikit-learn matplotlib
python model.py
```

## Conclusion
The Logistic Regression model achieved 96.49% testing accuracy and demonstrated strong binary classification performance.
