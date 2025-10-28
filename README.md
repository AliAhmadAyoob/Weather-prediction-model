# 🌦️ Weather Classification using Logistic Regression

This project predicts **weather conditions** (Clear, Cloudy, Rain, Snow, Fog) using a **Logistic Regression** model trained on environmental data.

---

## 📘 Table of Contents
1. [Overview](#overview)
2. [Features](#features)
3. [Dataset](#dataset)
4. [Installation](#installation)
5. [Usage](#usage)
6. [Model Workflow](#model-workflow)
7. [Results](#results)
8. [Technologies Used](#technologies-used)
9. [License](#license)

---

## 🧠 Overview

This Jupyter Notebook project focuses on **weather classification** using Python and Machine Learning.  
It preprocesses raw weather data, standardizes categories, encodes variables, scales features, and trains a **Logistic Regression** model to predict weather conditions.

---

## ✨ Features

- Cleans and preprocesses raw weather data  
- Encodes categorical features  
- Scales numerical data with `MinMaxScaler`  
- Trains and evaluates a Logistic Regression model  
- Measures performance using R² and RMSE  

---

## 📊 Dataset

The dataset file used is **`oDoQdY.csv`**, which contains:
- Date/Time (removed during preprocessing)
- Various weather-related attributes
- Target column: `Weather`

**Preprocessing includes:**
- Removing duplicates  
- Dropping `Date/Time` column  
- Standardizing categories (e.g., Drizzle → Rain, Haze → Fog)

---

## ⚙️ Installation

Make sure Python 3.8+ is installed, then install dependencies:

```bash
pip install pandas scikit-learn numpy matplotlib
```
## 🧩 Model Workflow

### Import Libraries
```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import r2_score, root_mean_squared_error
```

### Load Dataset
```python
df = pd.read_csv('oDoQdY.csv')
```

### Clean Data
```python
df.drop(columns=['Date/Time'], inplace=True)
df.Weather = df.Weather.apply(lambda x: 'Clear' if 'Clear' in x
                              else 'Cloudy' if 'Cloudy' in x
                              else 'Snow' if 'Snow' in x
                              else 'Rain' if 'Rain' in x
                              else 'Fog' if 'Fog' in x
                              else x)
```

### Encode and Split
```python
X = df.drop(columns=['Weather'])
y = LabelEncoder().fit_transform(df['Weather'])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

### Train and Evaluate
```python
model = LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_train)
print("R² Score:", r2_score(y_train, y_pred))
```

---

## 📈 Results

- Successfully trained a **Logistic Regression** model  
- Cleaned and standardized multiple weather categories  
- Evaluated model using **R² Score** and **RMSE**  

**You can enhance performance by:**
- Trying Decision Tree or Random Forest models  
- Applying feature selection and hyperparameter tuning  
- Visualizing results with confusion matrices  

---

## 🛠️ Technologies Used

| Category | Tools / Libraries |
|-----------|------------------|
| Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Environment | Jupyter Notebook |

---

## 🏁 License

This project is open-source and available for **educational and personal use**.
```
