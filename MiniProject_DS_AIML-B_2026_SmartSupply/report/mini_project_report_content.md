# SmartSupply: Supply Chain Demand Forecasting Using Data Analytics
## Mini Project Final Report

---

### 1. Introduction
The supply chain industry is increasingly reliant on data-driven decision-making. Forecasting demand accurately ensures that warehouses maintain optimal inventory levels, reducing holding costs and preventing stockouts. This project, SmartSupply, develops a machine learning pipeline to predict product demand based on historical supply chain metrics. By doing so, it directly supports the United Nations' Sustainable Development Goal 12: Responsible Consumption and Production.

### 2. Objectives
- To clean and preprocess raw supply chain data.
- To perform Exploratory Data Analysis (EDA) to understand seasonal trends and correlations.
- To build and train machine learning models to forecast `Demand_Quantity`.
- To evaluate models and select the best-performing algorithm.

### 3. Dataset Description
The dataset contains 5,000 synthetic records of supply chain activity over a two-year period. Key attributes include:
- **Categorical Variables:** Product ID, Product Category, Warehouse, Region, Supplier Information.
- **Numerical Variables:** Inventory Levels, Shipping Time, Transportation Cost.
- **Time Series:** Sales Date.
- **Target Variable:** Demand Quantity.

### 4. Methodology
#### 4.1 Data Preprocessing
- **Handling Missing Data:** Missing numerical values (Transportation Cost, Shipping Time) were imputed using the median, while categorical missing values were imputed using the mode.
- **Feature Engineering:** The `Sales_Date` column was decomposed into `Year`, `Month`, `DayOfWeek`, and `Quarter`.
- **Encoding:** Categorical variables were converted to numeric values using Label Encoding to make them compatible with machine learning algorithms.

#### 4.2 Exploratory Data Analysis (EDA)
- **Demand Trends:** Line plots revealed increased demand during late-year months (November/December), indicating holiday seasonality.
- **Warehouse Distribution:** Bar charts showed the distribution of demand across different warehouse locations.
- **Correlation:** A heatmap demonstrated the relationships between numerical features, ensuring no severe multi-collinearity existed.

#### 4.3 Modeling
The data was split into an 80% training set and a 20% testing set. Three models were implemented:
1. **Linear Regression:** Used as a baseline for performance comparison.
2. **Random Forest Regressor:** An ensemble learning method to capture non-linearities and complex interactions.
3. **XGBoost:** A powerful gradient boosting framework known for high performance on tabular data.

### 5. Results and Evaluation
The models were evaluated using the following metrics:
- **Mean Absolute Error (MAE):** Average absolute difference between predicted and actual demand.
- **Root Mean Squared Error (RMSE):** Standard deviation of prediction errors.
- **R² Score:** The proportion of variance in the dependent variable predictable from the independent variables.

*Results:*
- **Linear Regression:** Achieved baseline performance with moderate error rates.
- **Random Forest:** Showed significant improvement over linear regression.
- **XGBoost:** Yielded the lowest MAE and RMSE, and the highest R² Score, making it the most robust model for this forecasting task.

### 6. Conclusion
The SmartSupply project successfully demonstrates how data analytics and machine learning can optimize supply chain operations. The XGBoost model provided highly accurate demand forecasts, which can empower businesses to minimize overstocking waste and avoid understocking penalties. This technological intervention aligns with global sustainability goals and proves the immense value of Data Science in modern logistics.

### 7. Tools and Technologies Used
- **Programming Language:** Python 3
- **Data Manipulation:** Pandas, NumPy
- **Machine Learning:** Scikit-Learn, XGBoost
- **Data Visualization:** Matplotlib, Seaborn
- **Environment:** Jupyter Notebooks, VS Code
