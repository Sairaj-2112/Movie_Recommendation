import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix

class ContentBasedRecommender:
    def __init__(self, movies_df):
        self.movies = movies_df.copy()
        
        # Replace '|' with ' ' in genres so TfidfVectorizer can treat them as words
        self.movies['genres'] = self.movies['genres'].str.replace('|', ' ')
        
        # TF-IDF Vectorizer
        self.tfidf = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = self.tfidf.fit_transform(self.movies['genres'])
        
        # Compute cosine similarity matrix (linear_kernel is faster for tf-idf)
        self.cosine_sim = linear_kernel(self.tfidf_matrix, self.tfidf_matrix)
        
        # Create a reverse map of indices and movie titles
        # Some titles might have duplicate names with different years, dropping duplicates for mapping
        self.indices = pd.Series(self.movies.index, index=self.movies['title']).drop_duplicates()

    def recommend(self, title, num_recommendations=10):
        if title not in self.indices:
            return []
            
        # Get the index of the movie that matches the title
        idx = self.indices[title]
        
        # In case of duplicates, just take the first one
        if isinstance(idx, pd.Series):
            idx = idx.iloc[0]
            
        # Get pairwise similarity scores
        sim_scores = list(enumerate(self.cosine_sim[idx]))
        
        # Sort the movies based on similarity scores
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Get the scores of the most similar movies
        sim_scores = sim_scores[1:num_recommendations+1]
        
        # Get the movie indices
        movie_indices = [i[0] for i in sim_scores]
        
        # Return the top most similar movies
        return self.movies['title'].iloc[movie_indices].tolist()


class CollaborativeRecommender:
    def __init__(self, movies_df, ratings_df):
        self.movies = movies_df
        self.ratings = ratings_df
        
        # We need a user-movie matrix. We'll use a sparse matrix for efficiency.
        # Pivot the dataframe to get rows as movies and columns as users
        # Filling NaN with 0 since missing rating implies lack of interaction
        
        # To avoid MemoryError, let's filter out users with very few ratings and movies with very few ratings if needed
        # But for ml-latest-small, it fits in memory easily.
        
        movie_user_mat = ratings_df.pivot(index='movieId', columns='userId', values='rating').fillna(0)
        self.movie_to_idx = {
            movie: i for i, movie in enumerate(list(self.movies.set_index('movieId').loc[movie_user_mat.index].title))
        }
        
        self.movie_user_mat_sparse = csr_matrix(movie_user_mat.values)
        
        # Train KNN
        self.model = NearestNeighbors(metric='cosine', algorithm='brute', n_neighbors=20, n_jobs=-1)
        self.model.fit(self.movie_user_mat_sparse)

    def recommend(self, title, num_recommendations=10):
        # Recommend similar movies based on user rating behavior (Item-based collaborative filtering)
        if title not in self.movie_to_idx:
            return []
            
        idx = self.movie_to_idx[title]
        
        distances, indices = self.model.kneighbors(self.movie_user_mat_sparse[idx], n_neighbors=num_recommendations+1)
        
        # The first element is the movie itself (distance 0), so we skip it
        recommendations = []
        # sort by distances
        raw_recommends = \
            sorted(list(zip(indices.squeeze().tolist(), distances.squeeze().tolist())), key=lambda x: x[1])[1:]
            
        # reverse map back to title
        idx_to_movie = {v: k for k, v in self.movie_to_idx.items()}
        for idx, dist in raw_recommends:
            recommendations.append(idx_to_movie[idx])
            
        return recommendations
