import os
import requests
import zipfile
import pandas as pd
from io import BytesIO

DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATA_DIR = "data"
EXTRACT_DIR = os.path.join(DATA_DIR, "ml-latest-small")

def download_and_extract_data():
    """Downloads and extracts the MovieLens dataset if it doesn't exist."""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        
    movies_path = os.path.join(EXTRACT_DIR, "movies.csv")
    ratings_path = os.path.join(EXTRACT_DIR, "ratings.csv")
    
    if os.path.exists(movies_path) and os.path.exists(ratings_path):
        print("Dataset already exists.")
        return
        
    print(f"Downloading dataset from {DATASET_URL}...")
    response = requests.get(DATASET_URL)
    response.raise_for_status()
    
    print("Extracting dataset...")
    with zipfile.ZipFile(BytesIO(response.content)) as z:
        z.extractall(DATA_DIR)
        
    print("Dataset downloaded and extracted.")

def load_data():
    """Loads movies and ratings dataframes."""
    download_and_extract_data()
    
    movies_path = os.path.join(EXTRACT_DIR, "movies.csv")
    ratings_path = os.path.join(EXTRACT_DIR, "ratings.csv")
    
    movies = pd.read_csv(movies_path)
    ratings = pd.read_csv(ratings_path)
    
    return movies, ratings

if __name__ == "__main__":
    movies, ratings = load_data()
    print(f"Loaded {len(movies)} movies and {len(ratings)} ratings.")
