# Task 6: Correlation Heatmap
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Sample dataset (student scores)
data = {
    'Math': [88, 92, 80, 89, 100, 67, 79, 90, 87, 95],
    'Science': [85, 95, 78, 88, 93, 65, 77, 91, 86, 97],
    'English': [78, 85, 82, 87, 92, 70, 74, 89, 84, 90],
    'History': [82, 88, 80, 85, 90, 72, 76, 88, 84, 91]
}

df = pd.DataFrame(data)

# Calculate correlation matrix
correlation_matrix = df.corr()

# Plot heatmap
plt.figure(figsize=(8,6))
sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", linewidths=0.5)
plt.title("Correlation Heatmap of Student Scores", fontsize=14)
plt.show()
