import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Optional: Use a nicer style for the plots
sns.set(style="darkgrid")

df = pd.read_csv('covid_19_clean_complete.csv') 

# Display the first few rows
print("First 5 rows of the dataset:")
print(df.head())

# Rename columns for consistency and ease of use
df.rename(columns={
    'ObservationDate': 'Date',
    'Country/Region': 'Country',
    'Province/State': 'Province'
}, inplace=True)

# Convert 'Date' column to datetime
df['Date'] = pd.to_datetime(df['Date'])

# Fix for chained assignment warning: Use assignment instead of inplace=True
df['Province'] = df['Province'].fillna('Unknown')
df['Confirmed'] = df['Confirmed'].fillna(0)
df['Deaths'] = df['Deaths'].fillna(0)
df['Recovered'] = df['Recovered'].fillna(0)

# Display summary info
print("\nDataset info after cleaning:")
print(df.info())

# Group data by Date (worldwide aggregation)
daily_data = df.groupby('Date')[['Confirmed', 'Deaths', 'Recovered']].sum()

# Plot 1: Daily Confirmed Cases
plt.figure(figsize=(12, 6))
sns.lineplot(data=daily_data['Confirmed'], color='blue')
plt.title('Daily Confirmed COVID-19 Cases Worldwide')
plt.xlabel('Date')
plt.ylabel('Confirmed Cases')
plt.tight_layout()
plt.show()

# Plot 2: Daily Deaths
plt.figure(figsize=(12, 6))
sns.lineplot(data=daily_data['Deaths'], color='red')
plt.title('Daily COVID-19 Deaths Worldwide')
plt.xlabel('Date')
plt.ylabel('Deaths')
plt.tight_layout()
plt.show()

# Plot 3: Daily Recoveries
plt.figure(figsize=(12, 6))
sns.lineplot(data=daily_data['Recovered'], color='green')
plt.title('Daily COVID-19 Recoveries Worldwide')
plt.xlabel('Date')
plt.ylabel('Recoveries')
plt.tight_layout()
plt.show()