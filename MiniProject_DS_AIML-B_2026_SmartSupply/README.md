# MiniProject_DS_AIML-B_2026_SmartSupply

## Project Title
**SmartSupply: Supply Chain Demand Forecasting Using Data Analytics**

## SDG Goal
**Goal 12 – Responsible Consumption and Production**

---

## Abstract
Supply chain management is a critical component of modern global commerce, relying heavily on efficient logistics and accurate inventory control. A major challenge faced by businesses today is predicting future product demand to prevent stockouts and minimize overstocking. This project, "SmartSupply," leverages Data Science and Machine Learning techniques to forecast product demand and optimize supply chain operations. By analyzing historical supply chain data—including inventory levels, shipping times, regional demand, and transportation costs—we aim to uncover hidden patterns and seasonal trends.

The methodology involves a comprehensive data processing pipeline: data cleaning, missing value imputation, feature engineering, and exploratory data analysis (EDA). To achieve accurate demand forecasting, we implement and compare multiple predictive models, including Linear Regression, Random Forest Regressor, and XGBoost.

## Problem Statement
Supply chain management requires accurate demand predictions to avoid overstocking (which wastes capital and resources) and understocking (which loses sales and customers). Traditional simple historical averages fail to account for complex relationships between variables such as regional trends, seasonal shifts, shipping times, and inventory levels. This project analyzes historical supply chain data to forecast product demand and optimize logistics operations using Data Science and Machine Learning techniques.

## Dataset Source
A realistic synthetic supply chain dataset was generated for this project containing 5,000 records.
**Features Include:** Product ID, Product Category, Warehouse, Region, Sales Date, Demand Quantity, Inventory Levels, Shipping Time, Transportation Cost, Supplier Information.

## Methodology & Workflow
1. **Data Generation/Loading:** Ingest the raw data.
2. **Data Cleaning:** Handle missing values using median/mode imputation.
3. **Feature Engineering:** Extract date components (Year, Month, etc.) and label encode categorical variables.
4. **Exploratory Data Analysis (EDA):** Visualize demand trends over time, correlation, and warehouse volume.
5. **Model Training:** Train Linear Regression, Random Forest, and XGBoost models.
6. **Evaluation:** Compare model performance using MAE, RMSE, and R² Score.

## Tools Used
- **Language:** Python 3
- **Data Manipulation:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost
- **Data Visualization:** Matplotlib, Seaborn
- **Environment:** Jupyter Notebooks, VS Code

## Results
The XGBoost model achieved the highest R² score and lowest error rates (MAE, RMSE) among the models tested, proving its effectiveness for forecasting complex supply chain demand data.

---

## Team Members
- [Student Name 1] - [Roll Number/ID]
- [Student Name 2] - [Roll Number/ID]
- [Student Name 3] - [Roll Number/ID]
- [Student Name 4] - [Roll Number/ID]

---

## How to Run the Project Locally

### 1. Open in VS Code
Open the `MiniProject_DS_AIML-B_2026_SmartSupply` folder in VS Code.

### 2. Create and Activate Virtual Environment
Open the terminal in VS Code (`Ctrl` + `` ` ``) and run:
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment (Windows)
.\venv\Scripts\activate

# Activate virtual environment (Mac/Linux)
source venv/bin/activate
```

### 3. Install Requirements
```bash
pip install -r requirements.txt
```

### 4. Run the Pipeline Script
You can run the full pipeline to generate the dataset, output graphs, and evaluation results in one go:
```bash
python src/data_generation.py
python src/run_all.py
```

### 5. Open Jupyter Notebooks
Alternatively, you can explore the step-by-step notebooks:
```bash
jupyter notebook
```
Navigate to the `notebooks/` folder and run them in order (1, 2, 3).

---

## GitHub Commands

### Pushing to GitHub
```bash
git init
git add .
git commit -m "Initial commit: Set up project structure and generated dataset"
git branch -M main
git remote add origin <YOUR_GITHUB_REPO_URL>
git push -u origin main
```

### 5 Meaningful Commits Examples for Students
1. `git commit -m "Added data generation script and created raw dataset"`
2. `git commit -m "Implemented data cleaning and preprocessing pipeline"`
3. `git commit -m "Added Exploratory Data Analysis and generated visualizations"`
4. `git commit -m "Trained baseline Linear Regression and Random Forest models"`
5. `git commit -m "Implemented XGBoost model and added model evaluation metrics"`
