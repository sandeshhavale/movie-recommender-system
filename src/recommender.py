import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


class MovieRecommender:

    def __init__(self, movies):

        self.movies = movies.reset_index(drop=True)

        # Convert movie text into numerical vectors
        self.vectorizer = TfidfVectorizer(
            stop_words="english"
        )

        self.tfidf_matrix = self.vectorizer.fit_transform(
            self.movies["combined_features"]
        )

        print("Recommendation model initialized!")

    def recommend(self, movie_name, top_n=5):

        # Search for the movie
        matches = self.movies[
            self.movies["title"].str.contains(
                movie_name,
                case=False,
                regex=False,
                na=False
            )
        ]

        if matches.empty:

            print("Movie not found!")

            return pd.DataFrame()

        # Select the first matching movie
        movie_index = matches.index[0]

        selected_movie = self.movies.iloc[movie_index]["title"]

        # Calculate cosine similarity
        similarity_scores = linear_kernel(
            self.tfidf_matrix[movie_index],
            self.tfidf_matrix
        ).flatten()

        # Sort movies by similarity score
        similar_indices = similarity_scores.argsort()[::-1]

        recommendations = []

        for index in similar_indices:

            # Skip the selected movie
            if index == movie_index:
                continue

            recommendations.append({

                "title": self.movies.iloc[index]["title"],

                "genres": self.movies.iloc[index]["genres"],

                "similarity": round(
                    float(similarity_scores[index]), 3
                ),

                "average_rating": round(
                    float(self.movies.iloc[index]["average_rating"]), 2
                ),

                "rating_count": int(
                    self.movies.iloc[index]["rating_count"]
                )

            })

            if len(recommendations) == top_n:
                break

        print(f"\nRecommendations based on: {selected_movie}")

        return pd.DataFrame(recommendations)