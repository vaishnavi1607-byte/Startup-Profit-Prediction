# 📊 Startup Profit Prediction

### Machine Learning Project using Random Forest Regression

## 📌 Overview

Startup Profit Prediction is a Machine Learning-based web application that estimates the profit of a startup based on its investment details.

The project uses the **Random Forest Regression** algorithm to analyze research and development spending, administration expenses, marketing investments, and startup location to predict potential profit.

An interactive dashboard is developed using Streamlit to make predictions easily through a user-friendly interface.

## 🎯 Project Objectives

- Predict startup profit using Machine Learning.
- Understand the relationship between business investments and profit.
- Apply Random Forest Regression to a real-world business dataset.
- Develop an interactive web application for profit prediction.
- Visualize feature importance and decision-making using tree visualization.

## 📂 Dataset Information

**Dataset:** 50_Startups.csv

**Total Records:** 50

**Input Features:**

| Feature | Description |
|---|---|
| R&D Spend | Research and development expenditure |
| Administration | Administration expenditure |
| Marketing Spend | Marketing expenditure |
| State_Florida | Florida location indicator |
| State_New York | New York location indicator |

**Target Variable:** Profit

California is the baseline category because one-hot encoding was performed using `drop_first=True`.

## 🤖 Machine Learning Algorithm

**Random Forest Regressor**

Random Forest is a supervised machine learning algorithm that combines multiple decision trees to generate predictions.

### Model Configuration

- Number of Estimators: 100
- Criterion: Poisson
- Random State: 0
- Learning Type: Supervised Learning
- Problem Type: Regression

## ✨ Key Features

- Professional Streamlit dashboard.
- Startup investment input form.
- Startup location selection.
- Instant profit prediction.
- Investment summary table.
- Feature importance visualization.
- Individual decision tree visualization from the trained Random Forest model.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Pickle

## 📁 Project Structure

```text
Startup-Profit-Prediction/
│
├── app.py
├── Random_Forest.pkl
├── 50_Startups.csv
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/vaishnavi1607-byte/Startup-Profit-Prediction.git
```

### 2. Navigate to the project directory

```bash
cd Startup-Profit-Prediction
```

### 3. Install the required libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
python -m streamlit run app.py
```

### 5. Open the application

```text
http://localhost:8501
```

## 📈 Model Visualization

The application provides:

- Feature Importance Analysis to understand the contribution of each input feature.
- Random Forest Tree Visualization to explore the structure of an individual decision tree within the trained ensemble.

## 💡 Expected Outcome

The application generates an estimated startup profit based on the investment details entered by the user.

It also provides visual insights into the importance of different business investment factors.

## 👩‍💻 Author

**Vaishnavi A P**

Computer Science and Engineering

---

⭐ If you find this project useful, consider giving the repository a star!
