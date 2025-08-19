# Task 7: Sentiment Analysis on Tweets
from textblob import TextBlob
import pandas as pd

# Sample tweets dataset
data = {
    "tweet": [
        "I love the new phone I bought, it's amazing!",
        "The weather today is okay, nothing special.",
        "I am really disappointed with the service.",
        "This movie is fantastic, highly recommended!",
        "I'm feeling sick and tired of this situation."
    ]
}

df = pd.DataFrame(data)

# Function to classify sentiment
def get_sentiment(text):
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0:
        return "Positive"
    elif polarity == 0:
        return "Neutral"
    else:
        return "Negative"

# Apply sentiment analysis
df["Sentiment"] = df["tweet"].apply(get_sentiment)

# Show results
print(df)
