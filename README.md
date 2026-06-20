# 🚢 Titanic Survival Prediction — ML Model Evaluation & Tuning

> **Intern Task:** Evaluate and improve machine learning models using the Titanic dataset.  
> Covers baseline model training, key evaluation metrics, overfitting diagnosis, and GridSearchCV hyperparameter tuning.

---

## 📋 Project Summary

This project evaluates and optimises two classification models on the Titanic passenger survival dataset:

| Model | Accuracy | F1-Score |
|-------|----------|----------|
| Logistic Regression (Baseline) | **81.0%** | **0.764** |
| Decision Tree (Baseline) | 78.8% | 0.743 |
| Decision Tree (Tuned via GridSearchCV) | 79.9% | 0.739 |

**Key finding:** Logistic Regression is the strongest baseline. The Decision Tree overfits without tuning; GridSearchCV with `max_depth=3` significantly reduces the train-test accuracy gap from ~21% to ~5%.

---

## 📁 Repository Structure

```
titanic-ml-evaluation/
├── README.md
├── requirements.txt
├── notebooks/
│   └── model_evaluation_and_tuning.ipynb   # Full pipeline notebook
├── reports/
│   └── performance_report.md               # Detailed analysis report
└── images/
    ├── confusion_matrix.png                # LR & DT confusion matrices
    ├── roc_curve.png                       # ROC curves with AUC scores
    ├── feature_importance.png              # DT feature importances
    └── tuning_comparison.png              # Baseline vs tuned comparison
```

---

## 🗂️ Dataset

- **Source:** [Titanic Dataset — datasciencedojo](https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv)
- **Samples:** 891 passengers
- **Target:** `Survived` (0 = Not Survived, 1 = Survived)
- **Split:** 80% train / 20% test (stratified)

### Features Used

| Feature | Description |
|---------|-------------|
| `Pclass` | Ticket class (1 = 1st, 2 = 2nd, 3 = 3rd) |
| `Sex` | Passenger sex (encoded: male=1, female=0) |
| `Age` | Age in years (median-imputed) |
| `SibSp` | # siblings / spouses aboard |
| `Parch` | # parents / children aboard |
| `Fare` | Passenger fare |
| `Embarked_Q` | Embarked at Queenstown (one-hot) |
| `Embarked_S` | Embarked at Southampton (one-hot) |

---

## 🚀 Setup & Running

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/titanic-ml-evaluation.git
cd titanic-ml-evaluation
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the notebook

```bash
jupyter notebook notebooks/model_evaluation_and_tuning.ipynb
```

> The notebook downloads the dataset automatically — no manual download needed.

---

## 📊 Evaluation Metrics

| Metric | Purpose |
|--------|---------|
| **Accuracy** | Overall correct predictions |
| **Precision** | Of predicted survivors, how many actually survived |
| **Recall** | Of all actual survivors, how many were identified |
| **F1-Score** | Harmonic mean — balances precision & recall |

F1-Score was used as the GridSearchCV optimisation target due to mild class imbalance (62% / 38%).

---

## 🔧 Hyperparameter Tuning

GridSearchCV was applied to the Decision Tree across 90 parameter combinations × 5 CV folds:

```
Best parameters:
  criterion        : gini
  max_depth        : 3
  min_samples_leaf : 2
  min_samples_split: 2
```

---

## 📈 Results Visualisations

| Image | Preview |
|-------|---------|
| Confusion Matrices | `images/confusion_matrix.png` |
| ROC Curves | `images/roc_curve.png` |
| Feature Importance | `images/feature_importance.png` |
| Tuning Comparison | `images/tuning_comparison.png` |

---

## 📄 Report

See [`reports/performance_report.md`](reports/performance_report.md) for the full analysis including metric selection rationale, overfitting diagnosis, and model comparison.

---

## 🛠️ Tech Stack

- Python 3.10+
- scikit-learn · pandas · numpy · matplotlib · seaborn · jupyter
