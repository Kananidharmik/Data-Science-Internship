# Movie Recommendation System using Content-Based Filtering (Cosine Similarity)

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# 1. Load the MovieLens dataset

movies = pd.read_csv("movies.csv")  # columns: movieId, title, genres

# Replace '|' with space for easier vectorization
movies['genres'] = movies['genres'].str.replace('|', ' ')

# 3. Convert genres to feature vectors
vectorizer = CountVectorizer()
genre_matrix = vectorizer.fit_transform(movies['genres'])

# 4. Compute cosine similarity
cosine_sim = cosine_similarity(genre_matrix, genre_matrix)

# 5. Recommendation function
def recommend_movies(title, num_recommendations=5):
    # Check if the movie exists
    if title not in movies['title'].values:
        return f"Movie '{title}' not found in dataset."
    
    # Get index of the given movie
    idx = movies[movies['title'] == title].index[0]
    
    # Get similarity scores for this movie
    sim_scores = list(enumerate(cosine_sim[idx]))
    
    # Sort movies based on similarity (excluding itself)
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:num_recommendations+1]
    
    # Get movie titles
    movie_indices = [i[0] for i in sim_scores]
    return movies['title'].iloc[movie_indices]

# 6. Example usage

print("Recommendations for 'Toy Story (1995)':")
print(recommend_movies('Toy Story (1995)', 5))
