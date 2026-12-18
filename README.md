# 🎬 CineMatch - Movie Recommendation System
Content-based recommender using **pandas + NumPy** (custom TF-IDF + cosine similarity) with a **Streamlit** UI.

## Run
```bash
python -m venv venv
venv\Scripts\activate        # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
## Use your own dataset
Keep the same columns in `data/movies.csv`: title, year, genres, keywords, cast, director, rating, overview
(multiple values separated by `|`). Optional column: `poster_url`.
