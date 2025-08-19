import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
matches = pd.read_csv("matches.csv")
deliveries = pd.read_csv("deliveries.csv")

# 1. Most Winning Teams
winning_teams = matches['winner'].value_counts().head(10)
plt.figure(figsize=(10,5))
sns.barplot(x=winning_teams.values, y=winning_teams.index, hue=winning_teams.index, palette="viridis", legend=False)
plt.title("Most Winning Teams in IPL History")
plt.xlabel("Number of Wins")
plt.ylabel("Team")
plt.show()

# 2. Top Run Scorers
top_scorers = deliveries.groupby('batsman')['batsman_runs'].sum().sort_values(ascending=False).head(10)
plt.figure(figsize=(10,5))
sns.barplot(x=top_scorers.values, y=top_scorers.index, hue=top_scorers.index, palette="magma", legend=False)
plt.title("Top Run Scorers in IPL")
plt.xlabel("Total Runs")
plt.ylabel("Batsman")
plt.show()

# 3. Stadium Trends
stadium_matches = matches['venue'].value_counts().head(10)
plt.figure(figsize=(10,5))
sns.barplot(x=stadium_matches.values, y=stadium_matches.index, hue=stadium_matches.index, palette="coolwarm", legend=False)
plt.title("Top Stadiums by Number of Matches")
plt.xlabel("Matches Hosted")
plt.ylabel("Stadium")
plt.show()

# 4. Toss Winner vs Match Winner
toss_match = matches[matches['toss_winner'] == matches['winner']]
toss_win_percentage = (len(toss_match) / len(matches)) * 100
print(f"Percentage of matches where toss winner also won the match: {toss_win_percentage:.2f}%")

# 5. Most Man of the Match Awards
mom_awards = matches['player_of_match'].value_counts().head(10)
plt.figure(figsize=(10,5))
sns.barplot(x=mom_awards.values, y=mom_awards.index, hue=mom_awards.index, palette="cubehelix", legend=False)
plt.title("Top 10 Man of the Match Winners")
plt.xlabel("Awards")
plt.ylabel("Player")
plt.show()
