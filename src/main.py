from data_loader import load_movies, prepare_movies
from recommender import MovieRecommender


def main():

    print("=" * 50)
    print("       MOVIE RECOMMENDATION SYSTEM")
    print("=" * 50)

    # Load dataset
    movies, ratings = load_movies()

    # Prepare dataset
    movies = prepare_movies(movies, ratings)

    # Initialize recommendation model
    recommender = MovieRecommender(movies)

    print("\nMovie Recommendation System is Ready!")

    while True:

        movie_name = input(
            "\nEnter a movie name (or type 'exit'): "
        ).strip()

        if movie_name.lower() == "exit":

            print("Thank you for using the Movie Recommender!")

            break

        if not movie_name:

            print("Please enter a movie name.")

            continue

        # Generate recommendations
        results = recommender.recommend(
            movie_name,
            top_n=5
        )

        if not results.empty:

            print("\nRecommended Movies:")

            print(
                results.to_string(index=False)
            )


if __name__ == "__main__":
    main()
