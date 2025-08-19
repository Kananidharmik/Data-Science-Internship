# Task 5: Salary Prediction Model using Linear Regression

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# 1. Load dataset (you can replace with your own CSV file path or Kaggle dataset)
df = pd.read_csv("Salary_Data.csv")  # Ensure this file exists in your working directory

# 2. Separate features (X) and target (y)
X = df[['YearsExperience']]
y = df['Salary']

# 3. Create and train the model
model = LinearRegression()
model.fit(X, y)

# 4. Predictions on training data
y_pred = model.predict(X)

# 5. Evaluate model
mse = mean_squared_error(y, y_pred)
print(f"Mean Squared Error: {mse}")

# 6. Model parameters
print(f"Model Coefficient (Slope): {model.coef_[0]}")
print(f"Model Intercept: {model.intercept_}")

# 7. Predict salary for 5.5 years of experience (with feature name to avoid warnings)
years_exp_df = pd.DataFrame({"YearsExperience": [5.5]})
predicted_salary = model.predict(years_exp_df)[0]
print(f"Predicted salary for 5.5 years of experience: {predicted_salary:.2f}")
