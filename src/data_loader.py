import pandas as pd


def load_movies():

    movies_path = "data/movies.csv"
    ratings_path = "data/ratings.csv"

    movies = pd.read_csv(movies_path)
    ratings = pd.read_csv(ratings_path)

    return movies, ratings


def prepare_movies(movies, ratings):

    print("Preparing movie data...")

    # Calculate average rating for every movie
    average_ratings = ratings.groupby("movieId")["rating"].mean()

    # Count how many users rated every movie
    rating_counts = ratings.groupby("movieId")["rating"].count()

    # Merge ratings information with movies
    movies["average_rating"] = movies["movieId"].map(average_ratings)

    movies["rating_count"] = movies["movieId"].map(rating_counts)

    # Handle missing values
    movies["average_rating"] = movies["average_rating"].fillna(0)

    movies["rating_count"] = movies["rating_count"].fillna(0)

    movies["genres"] = movies["genres"].fillna("")

    # Prepare features for recommendation
    movies["combined_features"] = (
        movies["title"] + " " +
        movies["genres"].str.replace("|", " ", regex=False)
    )

    print("Movie data prepared successfully!")

    return movies