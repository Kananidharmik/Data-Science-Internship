# Task 8: Data Cleaning Challenge
import pandas as pd
import numpy as np

# Step 1: Create a messy dataset
data = {
    "Name": ["John", "Anna", "Mike", "Sara", None, "Tom", "Lucy"],
    "Age": [25, np.nan, 45, 33, 29, 250, 40],   # 250 is an outlier
    "Salary": ["50000", "55000", None, "48000", "52000", "60000", "50000"],
    "Joining Date": ["2020-01-15", "15-02-2019", "2018/03/20", None, "2020-05-10", "2021-07-01", "2021-08-15"]
}

df = pd.DataFrame(data)

print("Original Dataset:")
print(df)

# Step 2: Handle Null Values
# Fill missing 'Name' with "Unknown"
df["Name"] = df["Name"].fillna("Unknown")

# Fill missing 'Age' with median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill missing 'Salary' with mean (convert to numeric first)
df["Salary"] = pd.to_numeric(df["Salary"], errors="coerce")
df["Salary"] = df["Salary"].fillna(df["Salary"].mean())

# Fill missing 'Joining Date' with a placeholder date
df["Joining Date"] = df["Joining Date"].fillna("2000-01-01")

# Step 3: Data Type Conversion
# Ensure 'Salary' is float
df["Salary"] = df["Salary"].astype(float)

# Convert 'Joining Date' to datetime
df["Joining Date"] = pd.to_datetime(df["Joining Date"], errors="coerce")

# Step 4: Outlier Detection & Treatment
# We'll cap 'Age' above 100 to median value
median_age = df["Age"].median()
df.loc[df["Age"] > 100, "Age"] = median_age

print("\nCleaned Dataset:")
print(df)

