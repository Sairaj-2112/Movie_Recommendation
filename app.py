import streamlit as st
import pandas as pd
from dataset import load_data
from recommenders import ContentBasedRecommender, CollaborativeRecommender
import urllib.parse

# Set page configuration
st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🍿",
    layout="wide"
)

# Title and description
st.title("🍿 Movie Recommendation System")
st.markdown("Discover your next favorite movie! Select a movie you like, and we'll recommend similar ones based on **Genres** (Content-Based) and **User Ratings** (Collaborative Filtering).")

# Cache data loading so it only runs once
@st.cache_data
def get_data():
    return load_data()

# Cache model instantiation so it only runs once
@st.cache_resource
def get_recommenders(_movies, _ratings):
    cb = ContentBasedRecommender(_movies)
    cf = CollaborativeRecommender(_movies, _ratings)
    return cb, cf

import hashlib

def display_movie_card(title):
    # Generates a pseudo-random hue based on the movie title
    hash_val = int(hashlib.md5(title.encode('utf-8')).hexdigest(), 16)
    hue = hash_val % 360
    
    # Create a beautiful CSS-styled card that looks like a modern poster
    html = f"""
    <div style="
        background: linear-gradient(135deg, hsl({hue}, 70%, 30%), hsl({(hue+40)%360}, 70%, 15%));
        border-radius: 12px;
        padding: 15px;
        height: 280px;
        display: flex;
        align-items: center;
        justify-content: center;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.5);
        margin-bottom: 10px;
        border: 1px solid rgba(255,255,255,0.1);
    ">
        <h3 style="color: white; font-family: 'Inter', sans-serif; text-shadow: 2px 2px 4px rgba(0,0,0,0.8); margin: 0; font-size: 1.1rem; line-height: 1.4;">
            {title}
        </h3>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)

try:
    with st.spinner("Loading dataset and initializing models..."):
        movies, ratings = get_data()
        cb_recommender, cf_recommender = get_recommenders(movies, ratings)
    
    # Get all movie titles for the dropdown
    movie_titles = movies['title'].sort_values().tolist()
    
    # Sidebar for controls
    st.sidebar.header("Settings")
    num_recommendations = st.sidebar.slider("Number of Recommendations", min_value=1, max_value=10, value=5)
    
    # Main search area
    st.subheader("Search for a Movie")
    
    selected_movie = st.selectbox(
        "Start typing a movie title...",
        options=[""] + movie_titles,
        index=0
    )
    
    if selected_movie:
        st.divider()
        st.subheader(f"Recommendations for: **{selected_movie}**")
        
        # Display the poster for the selected movie
        col_main, _ = st.columns([1, 4])
        with col_main:
            display_movie_card(selected_movie)
            
        st.divider()
        
        # Create two columns for the two models
        st.markdown("### 🎭 Content-Based Filtering")
        cb_recs = cb_recommender.recommend(selected_movie, num_recommendations=num_recommendations)
        
        if cb_recs:
            cols = st.columns(num_recommendations)
            for col, rec in zip(cols, cb_recs):
                with col:
                    display_movie_card(rec)
        else:
            st.warning("No recommendations found.")
            
        with st.expander("🤔 How did we choose these? (Content-Based)"):
            st.write(
                "This algorithm completely ignores user ratings. Instead, it looks purely at the **genres** "
                f"of *{selected_movie}*. It converts the genres into a mathematical vector and finds other movies "
                "in the database that have the most similar (or exact same) genre combinations using a formula called Cosine Similarity."
            )
            
        st.divider()
        
        st.markdown("### 👥 Collaborative Filtering")
        cf_recs = cf_recommender.recommend(selected_movie, num_recommendations=num_recommendations)
        
        if cf_recs:
            cols = st.columns(num_recommendations)
            for col, rec in zip(cols, cf_recs):
                with col:
                    display_movie_card(rec)
        else:
            st.warning("No recommendations found.")
            
        with st.expander("🤔 How did we choose these? (Collaborative)"):
            st.write(
                "This algorithm ignores genres completely. Instead, it looks at the massive database of **user rating history**. "
                f"It finds the exact users who gave *{selected_movie}* a high rating, and then checks what other movies "
                "those specific users also liked. It recommends these movies because users with similar tastes to you enjoyed them."
            )

except Exception as e:
    st.error(f"An error occurred: {e}")
