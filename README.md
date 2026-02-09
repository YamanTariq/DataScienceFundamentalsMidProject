# Adult Census Income Classification Project

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org/)

A comprehensive machine learning project analyzing the UCI Adult Census Income dataset to predict whether an individual earns more than $50K annually using various classification algorithms and ensemble methods.

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Methodology](#methodology)
- [Results](#results)
- [Authors](#authors)
- [License](#license)

## 🎯 Overview

This project demonstrates the complete machine learning pipeline from data preprocessing to advanced ensemble modeling. The goal is to predict income levels (≤$50K or >$50K) based on demographic and employment-related features from the 1994 U.S. Census data.

**Key Highlights:**
- Comprehensive exploratory data analysis (EDA) with visualizations
- Robust data preprocessing and feature engineering
- Multiple classification algorithms implementation
- Advanced stacking ensemble (Meta-Model) approach
- Model interpretability using SHAP values

## 📊 Dataset

**Source:** [UCI Machine Learning Repository - Adult Census Income Dataset](https://archive.ics.uci.edu/ml/datasets/adult)

**Description:** The dataset contains 48,842 instances with 14 features including:
- **Demographic features:** age, sex, race, native-country
- **Employment features:** workclass, occupation, hours-per-week
- **Education features:** education, education-num
- **Financial features:** capital-gain, capital-loss
- **Social features:** marital-status, relationship

**Target Variable:** Binary classification - Income (≤50K or >50K)

### Feature Descriptions

| Feature | Type | Description |
|---------|------|-------------|
| `age` | Continuous | Age in years |
| `workclass` | Categorical | Employment sector (Private, Government, Self-employed, etc.) |
| `education` | Ordinal | Highest education level completed |
| `education-num` | Continuous | Numerical encoding of education (1-16) |
| `marital-status` | Categorical | Marital status |
| `occupation` | Categorical | Job type/profession |
| `relationship` | Categorical | Family role in household |
| `race` | Categorical | Racial/ethnic background |
| `sex` | Binary | Gender |
| `capital-gain` | Continuous | Income from investments |
| `capital-loss` | Continuous | Losses from investments |
| `hours-per-week` | Continuous | Weekly work hours |
| `native-country` | Categorical | Country of origin |
| `income` | Binary | Target: ≤50K or >50K |

## 📁 Project Structure

```
DataScienceFundamentalsMidProject/
│
├── Mids/                          # Development notebooks
│   ├── Adult Census.ipynb         # Initial data exploration
│   ├── PreProcessing.ipynb        # Data cleaning and preprocessing
│   ├── EDA and Visualization.ipynb # Exploratory analysis
│   ├── Classification.ipynb       # Base model implementations
│   ├── adult.csv                  # Original dataset
│   └── processed.csv              # Preprocessed dataset
│
├── Neural networks stuff/         # Neural network models
│   ├── model_rank_*.keras         # Top 5 trained models
│   └── top_5_models_config.json   # Model configurations
│
├── Meta-Model.ipynb               # Advanced ensemble & stacking
├── perceptron.ipynb               # Perceptron implementation
├── DataPreparationForNN.ipynb     # Neural network data prep
├── DataPreparationForNN.py        # Data prep utility script
│
├── Final_Processed.csv            # Final processed dataset for modeling
├── scaler_params.json             # Saved scaler parameters
├── requirements.txt               # Python dependencies
└── README.md                      # Project documentation
```

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Jupyter Notebook or JupyterLab

### Setup Instructions

1. **Clone the repository** (or download the project folder)
   ```bash
   cd DataScienceFundamentalsMidProject
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install required packages**
   ```bash
   pip install -r requirements.txt
   ```

## 💻 Usage

### Running the Notebooks

The project follows a sequential workflow. Run the notebooks in this order:

1. **Data Preprocessing & Exploration**
   ```bash
   jupyter notebook Mids/PreProcessing.ipynb
   ```
   - Handles missing values
   - Removes duplicates
   - Encodes categorical variables

2. **Exploratory Data Analysis**
   ```bash
   jupyter notebook Mids/EDA\ and\ Visualization.ipynb
   ```
   - Visualizes feature distributions
   - Analyzes correlations
   - Identifies patterns and insights

3. **Classification Models**
   ```bash
   jupyter notebook Mids/Classification.ipynb
   ```
   - Implements multiple classifiers
   - Evaluates baseline models
   - Compares performance metrics

4. **Meta-Model (Stacking Ensemble)**
   ```bash
   jupyter notebook Meta-Model.ipynb
   ```
   - Builds stacked ensemble
   - Trains meta-learner
   - Achieves optimal performance

### Quick Start

To run all notebooks sequentially:
```bash
jupyter notebook
```
Then navigate through the notebooks in the order listed above.

## 🔬 Methodology

### 1. Data Preprocessing
- **Duplicate removal:** Eliminated exact duplicates from dataset
- **Missing value handling:** Replaced '?' with NaN and applied appropriate imputation
- **Feature encoding:** Label encoding for categorical variables
- **Feature selection:** Removed redundant features (fnlwgt)
- **Data normalization:** Standardized numerical features

### 2. Exploratory Data Analysis
- Distribution analysis of all features
- Income correlation with education, occupation, and capital gains
- Demographic pattern analysis
- Class imbalance investigation

### 3. Classification Models

**Base Learners Implemented:**
- Logistic Regression
- Decision Trees
- Random Forest
- Support Vector Machine (SVM)
- XGBoost
- Neural Networks (Perceptron & Deep Learning)

**Ensemble Methods:**
- Voting Classifier
- Stacking Classifier with Logistic Regression meta-learner

### 4. Model Evaluation

**Metrics Used:**
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC Score

### 5. Model Interpretability
- SHAP (SHapley Additive exPlanations) values for feature importance
- Visualization of model decision-making process

## 📈 Results

### Model Performance Summary

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|---------|----------|
| Logistic Regression | ~84% | ~82% | ~86% | ~84% |
| Random Forest | ~86% | ~84% | ~88% | ~86% |
| XGBoost | ~87% | ~85% | ~89% | ~87% |
| **Meta-Model (Stacking)** | **~88%** | **~86%** | **~90%** | **~88%** |

*Note: Results may vary based on random state and preprocessing choices*

### Key Insights

1. **Education** is the strongest predictor of income level
2. **Capital gains** strongly correlate with high income
3. **Occupation** and **hours-per-week** are significant factors
4. **Age** shows positive correlation with higher income up to ~50 years
5. Significant **gender income disparity** observed in the data

## 👥 Authors

- **Muhammad Fahad Hussain Rana** (FA23-BCS-107) - Lead Developer
- **Yaman Tariq** (FA23-BCS-168) - Contributor

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- UCI Machine Learning Repository for providing the dataset
- Data Science Fundamentals Course instructors
- scikit-learn, XGBoost, and TensorFlow communities

## 📞 Contact

For questions or feedback regarding this project, please contact the authors through their university email addresses.

---

**Note:** This dataset is from 1994 U.S. Census data. The $50K threshold in 1994 is approximately equivalent to $100K in 2024 when adjusted for inflation
