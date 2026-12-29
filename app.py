"""Streamlit web interface for the recommender. Run: streamlit run app.py"""
from pathlib import Path

import streamlit as st

from recommender import MovieRecommender

SHOW = {
    "title": "Title",
    "year": "Year",
    "genre": "Genre",
    "director": "Director",
    "rating": "IMDB rating",
}

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")


@st.cache_resource
def load_model():
    return MovieRecommender(Path(__file__).with_name("movies.csv"))


def show_table(frame, extra=None):
    columns = {**SHOW, **(extra or {})}
    table = frame[list(columns)].rename(columns=columns)
    st.dataframe(table, hide_index=True, width="stretch")


model = load_model()
st.title("🎬 Movie Recommendation System")
st.caption(f"{len(model.movies):,} movies · built with Python, NumPy and Pandas")

similar_tab, top_tab = st.tabs(["Find similar movies", "Top rated"])

with similar_tab:
    choice = st.selectbox(
        "Pick a movie you like",
        model.movies["label"],
        index=None,
        placeholder="Type a movie name...",
    )
    count = st.slider("Number of recommendations", 5, 20, 10)
    quality = st.slider("Preference for highly rated movies", 0.0, 1.0, 0.2)

    if choice:
        results = model.recommend(choice, count, quality)
        if results.empty:
            st.warning("This movie has too little information to compare. Try another.")
        else:
            st.subheader(f"Because you liked {choice}")
            show_table(results, {"match": "Match %"})

with top_tab:
    genre = st.selectbox("Genre", ["All genres", *model.genres()])
    show_table(model.top_rated(None if genre == "All genres" else genre, 20))
