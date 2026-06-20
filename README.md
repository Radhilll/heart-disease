# Heart Disease Data Analysis using Python

## Project Overview

This project performs Exploratory Data Analysis (EDA) on a Heart Disease dataset using Python. The objective is to analyze patient health data, identify patterns, visualize relationships between features, and understand factors associated with heart disease.

---

## Dataset

Dataset Source: Kaggle

The dataset contains medical information of patients including:

* Age
* Sex
* Chest Pain Type
* Resting Blood Pressure
* Cholesterol
* Fasting Blood Sugar
* Resting ECG Results
* Maximum Heart Rate
* Exercise-Induced Angina
* ST Depression (Oldpeak)
* ST Slope
* Heart Disease (Target Variable)

### Target Variable

* 0 → No Heart Disease
* 1 → Heart Disease Present

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* KaggleHub
* Jupyter Notebook

---

## Project Workflow

### 1. Dataset Collection

The dataset is downloaded using KaggleHub.

```python
import kagglehub

path = kagglehub.dataset_download(
    "amirmahdiabbootalebi/heart-disease"
)
```

---

### 2. Data Loading

```python
import pandas as pd

df = pd.read_csv("heart.csv")
```

---

### 3. Data Exploration

Performed:

* Dataset overview
* Shape and columns inspection
* Data types checking
* Missing value analysis
* Duplicate value detection
* Statistical summary

```python
df.info()
df.describe().T
df.isnull().sum()
df.duplicated().sum()
```

---

### 4. Exploratory Data Analysis (EDA)

#### Heart Disease Distribution

Visualization of patients with and without heart disease.

```python
sns.countplot(x='HeartDisease', data=df)
```

---

#### Numerical Feature Analysis

Histogram plots for:

* Age
* Resting Blood Pressure
* Cholesterol
* Fasting Blood Sugar
* Maximum Heart Rate
* Oldpeak

```python
sns.histplot(df[column], kde=True)
```

---

#### Categorical Feature Analysis

Count plots for:

* Sex
* Chest Pain Type
* Resting ECG
* Exercise Angina
* ST Slope

```python
sns.countplot(x=column, data=df)
```

---

#### Outlier Detection

Boxplots are used to identify outliers in numerical features.

```python
sns.boxplot(x=df[column])
```

---

#### Correlation Analysis

Heatmap visualization of feature correlations.

```python
sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap='coolwarm'
)
```

---

#### Age vs Heart Disease

Relationship between patient age and heart disease.

```python
sns.boxplot(
    x='HeartDisease',
    y='Age',
    data=df
)
```

---

## Key Objectives

* Understand the distribution of heart disease cases.
* Analyze important health indicators.
* Detect outliers and anomalies.
* Identify correlations among variables.
* Generate insights for future machine learning models.

---

## Results

The analysis provides valuable insights into:

* Factors influencing heart disease.
* Distribution of patient characteristics.
* Correlations between medical features and heart disease.
* Patterns useful for predictive modeling.

---

## Future Improvements

* Data preprocessing
* Feature engineering
* Machine Learning model development
* Model evaluation and comparison
* Heart Disease prediction system deployment

---

## Author

**Radhil V**

B.Tech Information Technology
Cochin University of Science and Technology (CUSAT)

---
