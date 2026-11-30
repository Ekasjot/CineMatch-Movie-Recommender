import pickle
import gzip
import html
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


# ----------------------------- Page setup -----------------------------
st.set_page_config(
    page_title="CineMatch | Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent

# ----------------------------- Styling -----------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
    :root { color-scheme: light; }
    html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
    .stApp { background:#faf9f5; color:#292a23; }
    [data-testid="stHeader"] { background:rgba(250,249,245,0); }
    [data-testid="stMainBlockContainer"] { max-width:1120px; padding-top:2rem; padding-bottom:4rem; }
    .brand { display:flex; align-items:center; gap:10px; color:#55564c; font-size:.78rem; font-weight:700; letter-spacing:.16em; text-transform:uppercase; }
    .brand-mark { display:inline-flex; width:34px; height:34px; align-items:center; justify-content:center; border-radius:10px; background:#f2c94c; color:#29291f; font-size:17px; }
    .hero { padding:2.8rem 0 1.6rem; }
    .eyebrow { color:#9b7620; text-transform:uppercase; letter-spacing:.17em; font-size:.7rem; font-weight:700; margin-bottom:.8rem; }
    .hero h1 { font-family:'Manrope',sans-serif; font-weight:800; font-size:clamp(2.6rem,6vw,4.7rem); letter-spacing:-.065em; line-height:1.02; margin:0; color:#25251f; }
    .hero h1 span { color:#c49a23; }
    .hero p { color:#77776d; font-size:1.02rem; max-width:650px; line-height:1.75; margin-top:1.1rem; }
    .search-panel { background:#fff; border:1px solid #e9e6dc; border-radius:18px; padding:1.45rem 1.5rem 1rem; margin:1.2rem 0 2.3rem; box-shadow:0 8px 28px rgba(45,42,30,.045); }
    .panel-label { color:#292a23; font-weight:700; font-size:1rem; margin-bottom:.25rem; }
    .panel-hint { color:#89897e; font-size:.86rem; margin-bottom:1rem; }
    div[data-baseweb="select"] > div { background:#fff !important; border:1px solid #dedbd0 !important; border-radius:10px !important; min-height:50px; }
    div[data-baseweb="select"] input, div[data-baseweb="select"] span { color:#292a23 !important; }
    .stButton > button { width:100%; min-height:48px; border:1px solid #d6b13d; border-radius:10px; color:#28271f; font-weight:700; background:#f2ce62; box-shadow:none; transition:background .15s ease,transform .15s ease; }
    .stButton > button:hover { background:#eac34c; border-color:#cba52f; color:#28271f; transform:translateY(-1px); }
    .section-head { display:flex; align-items:end; justify-content:space-between; margin:2rem 0 1rem; }
    .section-head h2 { font-family:'Manrope',sans-serif; font-size:1.6rem; letter-spacing:-.045em; margin:0; color:#292a23; }
    .section-head p { margin:.35rem 0 0; color:#89897e; font-size:.84rem; }
    .movie-card { height:100%; min-height:220px; padding:1.2rem; border-radius:15px; border:1px solid #e9e6dc; background:#fff; box-shadow:0 7px 24px rgba(45,42,30,.04); }
    .card-top { display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:1rem; }
    .rank { color:#8a7a4b; font-size:.68rem; font-weight:700; letter-spacing:.11em; text-transform:uppercase; }
    .score { color:#78601d; background:#fbf3d9; border:1px solid #f0e2b4; padding:4px 8px; border-radius:20px; font-size:.69rem; font-weight:700; }
    .movie-card h3 { color:#292a23; font-family:'Manrope',sans-serif; font-size:1.08rem; line-height:1.3; margin:0 0 .55rem; }
    .genres { color:#a17c1e; font-size:.77rem; font-weight:700; margin-bottom:.8rem; }
    .overview { color:#77776d; font-size:.83rem; line-height:1.62; }
    .meta { color:#8a897e; font-size:.75rem; margin-top:1rem; padding-top:.75rem; border-top:1px solid #efede6; }
    .selected-box { border:1px solid #e9e6dc; border-radius:16px; padding:1.25rem 1.4rem; background:#fff; margin:.5rem 0 1.5rem; box-shadow:0 7px 24px rgba(45,42,30,.035); }
    .selected-title { font-family:'Manrope',sans-serif; color:#292a23; font-size:1.4rem; font-weight:800; }
    .selected-copy { color:#77776d; line-height:1.65; margin-top:.65rem; }
    .pill { display:inline-block; border-radius:20px; padding:5px 10px; color:#80651b; background:#fbf3d9; border:1px solid #f0e2b4; font-size:.73rem; margin:5px 5px 0 0; }
    .empty { border:1px dashed #dedbd0; border-radius:16px; padding:2.5rem 1rem; text-align:center; color:#858579; background:#fff; }
    .footer { text-align:center; color:#a09f94; font-size:.76rem; padding-top:2.5rem; }
    div[data-testid="stAlert"] { border-radius:10px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------- Load project files -----------------------------
@st.cache_resource(show_spinner="Loading your movie database…")
def load_assets():
    required = {
        "indices": BASE_DIR / "indices(1).pkl",
        "tfidf": BASE_DIR / "tfidf(1).pkl",
        "matrix": BASE_DIR / "tfidf_matrix.pkl",
        "df": BASE_DIR / "df(1).pkl.gz",
    }
    missing = [f"{name}: {path.name}" for name, path in required.items() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required project files: " + ", ".join(missing))

    with open(required["indices"], "rb") as f:
        indices = pickle.load(f)
    with open(required["tfidf"], "rb") as f:
        vectorizer = pickle.load(f)
    with open(required["matrix"], "rb") as f:
        tfidf_matrix = pickle.load(f)
    with gzip.open(required["df"], "rb") as f:
        movies = pickle.load(f)

    if "title" not in movies.columns:
        raise ValueError("The dataframe must contain a 'title' column.")
    if len(movies) != tfidf_matrix.shape[0]:
        raise ValueError(
            f"Data mismatch: dataframe has {len(movies)} rows but TF-IDF matrix has "
            f"{tfidf_matrix.shape[0]} rows."
        )
    return indices, vectorizer, tfidf_matrix, movies


try:
    indices, vectorizer, tfidf_matrix, movies = load_assets()
except Exception as exc:
    st.error("I couldn't load the recommender files.")
    st.code(str(exc))
    st.info(
        "Keep app.py and all four .pkl files in the same folder. "
        "If the error mentions scikit-learn versions, install scikit-learn==1.6.1."
    )
    st.stop()


# ----------------------------- Helpers -----------------------------
def safe_text(value, fallback="Not available"):
    if pd.isna(value) or str(value).strip() == "":
        return fallback
    return str(value).strip()


def recommend(movie_title, count=8):
    """Find nearest movies using the saved TF-IDF matrix and title-to-row Series."""
    row_number = int(indices.loc[movie_title])
    similarity = tfidf_matrix[row_number].dot(tfidf_matrix.T).toarray().ravel()
    similarity[row_number] = -1

    count = min(count, len(similarity) - 1)
    if count <= 0:
        return []

    # Partial sort first, then order only the selected candidates.
    candidate_ids = np.argpartition(similarity, -count)[-count:]
    candidate_ids = candidate_ids[np.argsort(similarity[candidate_ids])[::-1]]

    results = []
    for idx in candidate_ids:
        row = movies.iloc[int(idx)]
        results.append((row, float(similarity[idx])))
    return results


# ----------------------------- Header -----------------------------
st.markdown(
    '<div class="brand"><span class="brand-mark">▶</span> CINEMATCH <span style="color:#65718b;font-weight:500;letter-spacing:.08em;">/ FILM DISCOVERY</span></div>',
    unsafe_allow_html=True,
)
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">A little help choosing what to watch</div>
      <h1>Find your next<br><span>favourite film.</span></h1>
      <p>Start with a film you love. CineMatch will find titles from your library with similar stories, genres and themes.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Native Streamlit selectbox is searchable: click it and start typing to filter titles.
movie_titles = sorted(
    {str(title).strip() for title in movies["title"].dropna() if str(title).strip()},
    key=str.casefold,
)

st.markdown('<div class="search-panel">', unsafe_allow_html=True)
st.markdown('<div class="panel-label">Find a movie you like</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="panel-hint">Start typing a title — the dropdown filters the movie list as you type.</div>',
    unsafe_allow_html=True,
)

left, right = st.columns([4, 1], vertical_alignment="bottom")
with left:
    selected_movie = st.selectbox(
        "Movie title",
        options=movie_titles,
        index=None,
        placeholder="Search 45,000+ movie titles…",
        label_visibility="collapsed",
        help="Type a few letters to filter the available movie titles.",
    )
with right:
    find_movies = st.button("Find my movies  →", use_container_width=True)

st.markdown("</div>", unsafe_allow_html=True)

if find_movies:
    if not selected_movie:
        st.warning("Choose a movie first. Start typing in the search field to see suggestions.")
    else:
        st.session_state["cinematch_selected"] = selected_movie

# Render the result from session state so it remains visible after reruns.
chosen = st.session_state.get("cinematch_selected")

if chosen:
    selected_rows = movies[movies["title"].astype(str) == chosen]
    if selected_rows.empty:
        st.error("That title isn't in the movie dataframe. Please select it again.")
        st.stop()

    selected = selected_rows.iloc[0]
    chosen_html = html.escape(chosen)
    selected_genres = html.escape(safe_text(selected.get('genres'), 'Genre not listed'))
    selected_overview = html.escape(safe_text(selected.get('overview'), 'No synopsis available for this movie.'))
    selected_rating = html.escape(safe_text(selected.get('vote_average'), 'N/A'))
    selected_popularity = html.escape(safe_text(selected.get('popularity'), 'N/A'))
    st.markdown(
        f"""
        <div class="selected-box">
          <div class="eyebrow">Your selected movie</div>
          <div class="selected-title">{chosen_html}</div>
          <div style="margin-top:5px;">
            <span class="pill">{selected_genres}</span>
          </div>
          <div class="selected-copy">{selected_overview}</div>
          <div class="meta">⭐ {selected_rating} / 10&nbsp;&nbsp; · &nbsp;&nbsp;Popularity: {selected_popularity}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.spinner("Finding movies with a similar vibe…"):
        recommendations = recommend(chosen, count=8)

    st.markdown(
        f'<div class="section-head"><div><h2>Because you liked {chosen}</h2><p>Eight movies selected by TF-IDF similarity</p></div></div>',
        unsafe_allow_html=True,
    )

    if not recommendations:
        st.info("There aren't enough movies in the dataset to make recommendations.")
    else:
        for start in range(0, len(recommendations), 2):
            cols = st.columns(2, gap="large")
            for col, (movie, score) in zip(cols, recommendations[start:start + 2]):
                title = html.escape(safe_text(movie.get("title"), "Untitled movie"))
                genre = html.escape(safe_text(movie.get("genres"), "Genre not listed"))
                overview = safe_text(movie.get("overview"), "No synopsis available.")
                if len(overview) > 260:
                    overview = overview[:257].rsplit(" ", 1)[0] + "…"
                overview = html.escape(overview)
                rating = html.escape(safe_text(movie.get("vote_average"), "N/A"))
                with col:
                    st.markdown(
                        f"""
                        <div class="movie-card">
                          <div class="card-top">
                            <span class="rank">Recommended for you</span>
                            <span class="score">Similarity {score:.3f}</span>
                          </div>
                          <h3>{title}</h3>
                          <div class="genres">{genre}</div>
                          <div class="overview">{overview}</div>
                          <div class="meta">⭐ {rating} / 10</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            st.write("")

    if st.button("↻ Choose another movie", key="choose_another"):
        st.session_state.pop("cinematch_selected", None)
        st.rerun()
else:
    st.markdown(
        """
        <div class="empty">
          <div style="font-size:2rem;margin-bottom:.6rem;">🍿</div>
          <div style="color:#e5e7f2;font-weight:700;margin-bottom:.35rem;">Your recommendations are waiting</div>
          Pick a movie above and hit <b>Find my movies</b> to get started.
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="footer">CineMatch · Powered by your TF-IDF movie similarity model</div>',
    unsafe_allow_html=True,
)
