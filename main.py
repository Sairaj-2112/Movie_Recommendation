import argparse
from dataset import load_data
from recommenders import ContentBasedRecommender, CollaborativeRecommender

def main():
    parser = argparse.ArgumentParser(description="Movie Recommendation System")
    parser.add_argument("--movie", type=str, help="Title of the movie to get recommendations for")
    parser.add_argument("--type", type=str, choices=["content", "collab", "both"], default="both",
                        help="Type of recommendation (content, collab, or both)")
    parser.add_argument("--num", type=int, default=5, help="Number of recommendations to return")
    
    args = parser.parse_args()
    
    movie_title = args.movie
    
    if not movie_title:
        # Default movie if none provided for demonstration
        movie_title = "Toy Story (1995)"
        print(f"No movie provided. Using default: '{movie_title}'\n")

    print("Loading data...")
    movies, ratings = load_data()
    print("Data loaded successfully.\n")
    
    if args.type in ["content", "both"]:
        print(f"--- Content-Based Recommendations for '{movie_title}' ---")
        cb_recommender = ContentBasedRecommender(movies)
        cb_recs = cb_recommender.recommend(movie_title, num_recommendations=args.num)
        
        if not cb_recs:
            print(f"Movie '{movie_title}' not found in dataset.")
        else:
            for i, rec in enumerate(cb_recs, 1):
                print(f"{i}. {rec}")
        print()
        
    if args.type in ["collab", "both"]:
        print(f"--- Collaborative Filtering Recommendations for '{movie_title}' ---")
        cf_recommender = CollaborativeRecommender(movies, ratings)
        cf_recs = cf_recommender.recommend(movie_title, num_recommendations=args.num)
        
        if not cf_recs:
            print(f"Movie '{movie_title}' not found in dataset.")
        else:
            for i, rec in enumerate(cf_recs, 1):
                print(f"{i}. {rec}")
        print()

if __name__ == "__main__":
    main()
