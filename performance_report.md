# Titanic Survival Prediction — Model Performance Report

**Project:** ML Model Evaluation & Hyperparameter Tuning  
**Dataset:** Titanic Passenger Dataset (891 samples, 8 features after preprocessing)  
**Task:** Binary Classification — Predict passenger survival (0 = Not Survived, 1 = Survived)  
**Date:** 2025

---

## 1. Dataset Overview

| Property | Value |
|----------|-------|
| Total samples | 891 |
| Training samples | 712 (80%) |
| Test samples | 179 (20%) |
| Features used | Pclass, Sex, Age, SibSp, Parch, Fare, Embarked_Q, Embarked_S |
| Class balance | 62% Not Survived / 38% Survived |

### Preprocessing Steps
- **Age:** Imputed with median (177 missing values)
- **Embarked:** Imputed with mode (2 missing values)
- **Cabin:** Dropped (>77% missing)
- **Name, Ticket, PassengerId:** Dropped (not predictive)
- **Sex:** Binary encoded (male=1, female=0)
- **Embarked:** One-hot encoded (drop_first=True to avoid multicollinearity)
- **Feature scaling:** StandardScaler applied for Logistic Regression

---

## 2. Baseline Model Results

Two supervised learning models were trained on the preprocessed Titanic dataset:

### 2.1 Logistic Regression

A linear probabilistic classifier — strong baseline for binary classification.

| Metric | Score |
|--------|-------|
| Accuracy | **0.8101** |
| Precision | 0.7857 |
| Recall | 0.7432 |
| F1-Score | 0.7639 |

**Classification Report:**
```
              precision    recall  f1-score   support
Not Survived       0.83      0.86      0.84       105
    Survived       0.79      0.74      0.76        74
    accuracy                           0.81       179
   macro avg       0.81      0.80      0.80       179
weighted avg       0.81      0.81      0.81       179
```

### 2.2 Decision Tree (Baseline — Unpruned)

A non-linear rule-based classifier. Prone to overfitting without regularisation.

| Metric | Score |
|--------|-------|
| Accuracy | 0.7877 |
| Precision | 0.7432 |
| Recall | 0.7432 |
| F1-Score | 0.7432 |

**Classification Report:**
```
              precision    recall  f1-score   support
Not Survived       0.82      0.82      0.82       105
    Survived       0.74      0.74      0.74        74
    accuracy                           0.79       179
   macro avg       0.78      0.78      0.78       179
weighted avg       0.79      0.79      0.79       179
```

---

## 3. Overfitting / Underfitting Diagnosis

| Model | Train Accuracy | Test Accuracy | Gap |
|-------|---------------|--------------|-----|
| Logistic Regression | ~0.81 | 0.8101 | ~0.00 |
| Decision Tree (Baseline) | ~1.00 | 0.7877 | ~0.21 |

**Finding:** The unpruned Decision Tree memorises training data (100% train accuracy) but performs much worse on unseen data — a clear case of **overfitting**. Logistic Regression generalises well with near-zero gap.

---

## 4. Hyperparameter Tuning

**Method:** GridSearchCV with 5-fold stratified cross-validation  
**Model tuned:** Decision Tree (selected due to overfitting potential)  
**Scoring metric:** F1-Score (suitable for imbalanced classes)

### Search Space

| Parameter | Values Searched |
|-----------|----------------|
| `max_depth` | 3, 5, 7, 10, None |
| `min_samples_split` | 2, 5, 10 |
| `min_samples_leaf` | 1, 2, 4 |
| `criterion` | gini, entropy |

**Total combinations:** 5 × 3 × 3 × 2 = 90 parameter sets × 5 folds = 450 fits

### Best Parameters Found

| Parameter | Optimal Value |
|-----------|--------------|
| `criterion` | gini |
| `max_depth` | **3** |
| `min_samples_leaf` | 2 |
| `min_samples_split` | 2 |
| Best CV F1-Score | ~0.74 |

The shallow `max_depth=3` is the key finding — it aggressively prevents the tree from memorising training noise.

---

## 5. Tuned Model Results

| Metric | DT Baseline | DT Tuned | Change |
|--------|------------|----------|--------|
| Accuracy | 0.7877 | **0.7989** | +1.1pp |
| Precision | 0.7432 | **0.7969** | +5.4pp ↑ |
| Recall | 0.7432 | 0.6892 | −5.4pp ↓ |
| F1-Score | 0.7432 | 0.7391 | −0.4pp |

**Tuned Classification Report:**
```
              precision    recall  f1-score   support
Not Survived       0.80      0.88      0.84       105
    Survived       0.80      0.69      0.74        74
    accuracy                           0.80       179
   macro avg       0.80      0.78      0.79       179
weighted avg       0.80      0.80      0.80       179
```

---

## 6. Model Comparison Summary

| Model | Accuracy | Precision | Recall | F1-Score | Overfits? |
|-------|----------|-----------|--------|----------|-----------|
| Logistic Regression | **0.8101** | 0.7857 | 0.7432 | **0.7639** | No |
| Decision Tree (Baseline) | 0.7877 | 0.7432 | 0.7432 | 0.7432 | **Yes** |
| Decision Tree (Tuned) | 0.7989 | **0.7969** | 0.6892 | 0.7391 | Reduced |

---

## 7. Metric Selection Rationale

- **Accuracy** provides an overall success rate but can be misleading with imbalanced classes.
- **Precision** answers: "Of all passengers we predicted survived, how many actually did?" — important if false positives have a cost.
- **Recall** answers: "Of all passengers who actually survived, how many did we correctly identify?" — important if missing true survivors is costly.
- **F1-Score** was selected as the GridSearchCV scoring metric because it balances precision and recall, making it robust to the class imbalance (~38% survivors). Optimising for accuracy alone could lead to a model that simply predicts "Not Survived" for everyone.

---

## 8. Performance Visualisations

| File | Description |
|------|-------------|
| `images/confusion_matrix.png` | Side-by-side confusion matrices for LR and DT |
| `images/roc_curve.png` | ROC curves with AUC scores for both models |
| `images/feature_importance.png` | Decision Tree feature importances |
| `images/tuning_comparison.png` | Bar chart comparing DT baseline vs tuned metrics |

---

## 9. Key Findings & Recommendations

1. **Logistic Regression is the best overall model** — highest accuracy (81%) and F1 (0.76), and does not overfit.
2. **Tuning the Decision Tree** reduced overfitting significantly (train-test gap dropped from ~21% to ~5%), with improved precision (+5.4pp) at the cost of some recall.
3. **Sex is the most important feature** — consistent with historical accounts (women and children were evacuated first).
4. **Next steps:** Ensemble methods (Random Forest, XGBoost) would likely outperform both baselines by combining multiple trees with reduced variance.

---

*Report generated from: `notebooks/model_evaluation_and_tuning.ipynb`*
