"""CineMatch - Content-based Movie Recommendation System
Built with pandas + numpy only (custom TF-IDF + cosine similarity) and Streamlit UI.
"""
import html
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide")

DATA_PATH = Path(__file__).parent / "data" / "movies.csv"
# How much each column matters when judging similarity
WEIGHTS = {"genres": 3, "keywords": 2, "director": 2, "cast": 1, "overview": 1}
STOP = set("a an the and or of to in on with for his her their its is are who that this "
           "from by as at into after when must one two new young each".split())

CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
.hero {text-align:center; padding: 1.2rem 0 0.4rem;}
.hero h1 {font-size: 3.2rem; font-weight: 800; margin: 0;
  background: linear-gradient(90deg,#e50914,#ff8a00,#7b2ff7,#e50914);
  background-size: 300% 100%; -webkit-background-clip: text;
  -webkit-text-fill-color: transparent; animation: flow 6s linear infinite;}
.hero p {color:#9aa0b4; font-size:1.05rem; animation: fadeUp .9s ease both;}
@keyframes flow {to {background-position: 300% 0;}}
@keyframes fadeUp {from {opacity:0; transform: translateY(24px);} to {opacity:1; transform:none;}}
@keyframes grow {from {width:0;}}
.grid {display:grid; grid-template-columns: repeat(auto-fill,minmax(330px,1fr)); gap:18px; margin-top:12px;}
.card {display:flex; gap:14px; background:#161622; border:1px solid #26263a; border-radius:16px;
  padding:12px; opacity:0; animation: fadeUp .6s ease forwards;
  transition: transform .25s ease, box-shadow .25s ease, border-color .25s ease;}
.card:hover {transform: translateY(-6px) scale(1.015); border-color:#e50914;
  box-shadow: 0 12px 30px rgba(229,9,20,.25);}
.poster {flex:0 0 92px; height:132px; border-radius:12px; display:flex; align-items:center;
  justify-content:center; font-size:2.6rem; font-weight:800; color:#fff; overflow:hidden;}
.poster img {width:100%; height:100%; object-fit:cover;}
.info {flex:1; min-width:0;}
.title {font-size:1.08rem; font-weight:700; color:#fff;}
.meta {color:#9aa0b4; font-size:.82rem; margin:2px 0 6px;}
.chip {display:inline-block; background:#23233a; color:#cfd3ea; border-radius:20px;
  padding:1px 9px; font-size:.72rem; margin:0 4px 4px 0;}
.why {color:#b7bbd0; font-size:.78rem; margin:4px 0 8px;}
.bar {height:7px; background:#26263a; border-radius:8px; overflow:hidden;}
.bar span {display:block; height:100%; border-radius:8px;
  background: linear-gradient(90deg,#e50914,#ff8a00); animation: grow 1.2s ease both;}
.pct {font-size:.74rem; color:#ff8a00; margin-top:3px; font-weight:600;}
.pick {background: linear-gradient(135deg,#1d1d33,#2a1630); border:1px solid #3a2a4d;
  border-radius:16px; padding:14px 18px; animation: fadeUp .6s ease both;}
</style>
"""


# ---------------------------------------------------------------- model ----
def tokens(row):
    """Turn a movie row into a weighted list of tokens."""
    out = []
    for col, weight in WEIGHTS.items():
        if col == "overview":
            t = [w for w in re.findall(r"[a-z]+", row[col].lower()) if w not in STOP and len(w) > 2]
        else:  # keep multi-word names as one token, e.g. "christopher_nolan"
            t = [x.strip().lower().replace(" ", "_") for x in row[col].split("|") if x.strip()]
        out += t * weight
    return out


@st.cache_resource(show_spinner="Building recommendation engine...")
def build_model():
    df = pd.read_csv(DATA_PATH).fillna("").reset_index(drop=True)
    docs = [tokens(r) for _, r in df.iterrows()]
    vocab = {t: i for i, t in enumerate(sorted({t for d in docs for t in d}))}

    tf = np.zeros((len(docs), len(vocab)))                 # term counts
    for i, d in enumerate(docs):
        for t in d:
            tf[i, vocab[t]] += 1
    tf = np.log1p(tf)                                      # dampen repeats
    doc_freq = (tf > 0).sum(axis=0)
    idf = np.log((1 + len(docs)) / (1 + doc_freq)) + 1     # rare words matter more
    x = tf * idf
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.where(norms == 0, 1, norms)                 # unit vectors
    sim = x @ x.T                                          # cosine similarity matrix
    return df, sim


def recommend(df, sim, title, n=6, min_rating=0.0, genres=None):
    idx = df.index[df["title"] == title][0]
    scores = sim[idx].copy()
    scores[idx] = -1                                       # exclude itself
    res = df.assign(score=scores)
    res = res[res["rating"] >= min_rating]
    if genres:
        res = res[res["genres"].apply(lambda g: bool(set(g.split("|")) & set(genres)))]
    return res.sort_values("score", ascending=False).head(n)


def why(a, b):
    """Short human-readable reason for a recommendation."""
    bits = []
    if a["director"] and a["director"] == b["director"]:
        bits.append(f"🎬 Same director: {b['director']}")
    cast = sorted(set(a["cast"].split("|")) & set(b["cast"].split("|")))
    if cast:
        bits.append("🎭 Common cast: " + ", ".join(cast[:2]))
    kw = sorted(set(a["keywords"].split("|")) & set(b["keywords"].split("|")))
    if kw:
        bits.append("🔑 Shared themes: " + ", ".join(kw[:3]))
    return " · ".join(bits) or "Similar genres and story style"


# ------------------------------------------------------------------ ui -----
def card_html(row, i, source=None, show_score=True):
    hue = sum(map(ord, row["title"])) % 360
    poster_url = row.get("poster_url", "")
    poster = (f'<img src="{html.escape(poster_url)}">' if poster_url
              else html.escape(row["title"][0]))
    chips = "".join(f'<span class="chip">{html.escape(g)}</span>' for g in row["genres"].split("|"))
    reason = f'<div class="why">{html.escape(why(source, row))}</div>' if source is not None else ""
    pct = int(round(max(row.get("score", 0), 0) * 100))
    bar = (f'<div class="bar"><span style="width:{min(pct * 1.6, 100):.0f}%"></span></div>'
           f'<div class="pct">{pct}% match</div>') if show_score else ""
    return (f'<div class="card" style="animation-delay:{i * 0.09:.2f}s">'
            f'<div class="poster" style="background:linear-gradient(135deg,hsl({hue},70%,45%),hsl({(hue + 50) % 360},70%,22%))">{poster}</div>'
            f'<div class="info"><div class="title">{html.escape(row["title"])}</div>'
            f'<div class="meta">{row["year"]} · ⭐ {row["rating"]} · 🎞 {html.escape(row["director"])}</div>'
            f'{chips}{reason}{bar}</div></div>')


def render_grid(frame, source=None, show_score=True):
    cards = "".join(card_html(r, i, source, show_score) for i, (_, r) in enumerate(frame.iterrows()))
    st.markdown(f'<div class="grid">{cards}</div>', unsafe_allow_html=True)


def main():
    st.markdown(CSS, unsafe_allow_html=True)
    df, sim = build_model()
    all_genres = sorted({g for gs in df["genres"] for g in gs.split("|")})

    st.markdown('<div class="hero"><h1>🎬 CineMatch</h1>'
                '<p>Tell us one movie you love - we\'ll find your next favourite.</p></div>',
                unsafe_allow_html=True)

    with st.sidebar:
        st.header("⚙️ Filters")
        n = st.slider("Number of recommendations", 3, 12, 6)
        min_rating = st.slider("Minimum rating", 0.0, 9.0, 7.0, 0.1)
        genres = st.multiselect("Only these genres", all_genres)
        st.caption("Built with pandas, NumPy & Streamlit")

    titles = sorted(df["title"])
    if "movie" not in st.session_state:
        st.session_state.movie = "Inception"

    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    c1.selectbox("🔍 Pick a movie you like", titles, key="movie")
    if c2.button("🎲 Surprise me", width="stretch"):
        st.session_state.movie = str(np.random.choice(titles))
        st.rerun()

    tab1, tab2, tab3 = st.tabs(["✨ Recommendations", "🏆 Top Rated", "ℹ️ How it works"])

    with tab1:
        movie = st.session_state.movie
        src = df[df["title"] == movie].iloc[0]
        st.markdown(f'<div class="pick">Because you liked <b>{html.escape(movie)}</b> '
                    f'({src["year"]}) - {html.escape(src["overview"])}.</div>', unsafe_allow_html=True)
        recs = recommend(df, sim, movie, n, min_rating, genres)
        if recs.empty:
            st.warning("No movies match these filters. Try lowering the minimum rating.")
        else:
            render_grid(recs, source=src)
            st.download_button("⬇️ Download as CSV",
                               recs[["title", "year", "genres", "rating", "score"]].to_csv(index=False),
                               "recommendations.csv", "text/csv")

    with tab2:
        pool = df if not genres else df[df["genres"].apply(lambda g: bool(set(g.split("|")) & set(genres)))]
        render_grid(pool.sort_values("rating", ascending=False).head(12), show_score=False)

    with tab3:
        st.markdown("""
**Content-based filtering** - no user data needed.
1. Each movie's genres, keywords, director, cast and overview become weighted tokens (**pandas**).
2. Tokens are converted to a **TF-IDF** matrix - rare words (a director name) matter more than common ones (**NumPy**).
3. Every movie vector is normalised, then `X @ X.T` gives the **cosine similarity** of all movie pairs.
4. We sort the similarity row of your movie and show the top matches with the reason.
""")
        st.dataframe(df.drop(columns=["overview"]), width="stretch", hide_index=True)


main()
