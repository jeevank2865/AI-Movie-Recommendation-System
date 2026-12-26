
import streamlit as st
import pandas as pd
import requests
import pickle
from urllib.parse import urlencode
import numpy as np
import json
import csv
from pathlib import Path
import re

# STREAMLIT CONFIG
st.set_page_config(page_title="AI Movie Recommender", layout="wide")

import os
TMDB_API_KEY = os.environ.get('TMDB_API_KEY', '')

# SAFE REQUEST FUNCTION
def safe_request(url):
    if not TMDB_API_KEY:
        return None
    try:
        response = requests.get(url, timeout=2)
        return response.json() if response.ok else None
    except (requests.RequestException, ValueError):
        return None

# YOUTUBE EMBED FIX
def convert_to_embed(url):
    if not url:
        return None
    if "watch?v=" in url:
        key = url.split("watch?v=")[-1]
        return f"https://www.youtube.com/embed/{key}"
    return None

# PAGE BANNER + CSS
def show_html_banner():
    st.markdown(
        """
        <style>
            body {margin:0; padding:0;}
            .hero {
                padding: 40px;
                width: 100%;
                text-align: center;
                background: linear-gradient(to right, #0a0a0a, #1a1a1a);
                color: white;
                border-radius: 12px;
                margin-bottom: 15px;
            }
            .movie-box {
                background: #000;
                padding: 20px;
                color: white;
                border-radius: 15px;
                box-shadow: 0 0 15px rgba(255,255,255,0.1);
                margin-bottom: 20px;
            }
        </style>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class='hero'>
            <h1>🎬 AI Movie Recommendation System</h1>
            <p>Choose a favorite, blend your tastes, or explore a genre.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# LOAD MOVIE DATA
@st.cache_resource
def load_model():
    with open("movie_data.pkl", "rb") as f:
        return pickle.load(f)

movies, cosine_sim = load_model()

required = {"movie_id", "title", "overview", "tags"}
if not required.issubset(set(movies.columns)):
    st.error("❌ movie_data.pkl missing required columns.")
    st.stop()

# DIRECTOR SEARCH HELPER
def get_director_movies(director_name):
    try:
        return movies[movies['crew'].apply(lambda x: director_name in x)]['title'].tolist()
    except:
        return []

# UNIVERSAL TAG EXTRACTOR
def extract_tags(value):
    if isinstance(value, list):
        return [v.strip().lower() for v in value]

    if isinstance(value, str):
        parts = re.split(r"[|, ]+", value)
        return [p.strip().lower() for p in parts if len(p.strip()) > 2]

    return []

# Build list of all tags
@st.cache_resource(show_spinner=False)
def tag_choices():
    return sorted({tag.capitalize() for value in movies["tags"] for tag in extract_tags(value)})

all_tags = tag_choices()

# TMDB HELPERS
@st.cache_resource(show_spinner=False)
def poster_index():
    # TMDB-to-IMDb identifiers from GroupLens ml-latest-small/links.csv.
    with Path(__file__).with_name("data").joinpath("poster_ids.csv").open() as source:
        return {int(row["tmdb_id"]): row["imdb_id"] for row in csv.DictReader(source)}

def fetch_poster(movie_id):
    imdb_id = poster_index().get(int(movie_id))
    if imdb_id:
        return f"https://images.metahub.space/poster/small/{imdb_id}/img"
    return None

@st.cache_resource(show_spinner=False)
def catalog_details():
    path = Path(__file__).with_name("data") / "movie_details.json"
    return json.loads(path.read_text(encoding="utf-8"))

@st.cache_data(show_spinner=False, ttl=3600)
def fetch_movie_details(movie_id):
    rating, release, genres, language = catalog_details().get(str(movie_id), [""] * 4)
    row = movies.loc[movies["movie_id"] == movie_id].iloc[0]
    overview = row.get("overview", "")
    if isinstance(overview, list):
        overview = " ".join(overview)
    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={TMDB_API_KEY}"
    live = safe_request(url) or {}
    if live.get("vote_count", 0) > 0:
        rating = f"{live['vote_average']:.1f}"
    date = pd.to_datetime(live.get("release_date") or release, errors="coerce")
    return {
        "title": live.get("title") or row["title"],
        "overview": live.get("overview") or overview,
        "rating": f"{rating}/10 (TMDB)" if rating else "No recorded votes",
        "release": date.strftime("%d %b %Y") if pd.notna(date) else "Not recorded",
        "genres": ", ".join(g["name"] for g in live.get("genres", [])) or genres or "Not recorded",
        "original_language": live.get("original_language") or language or "Not recorded",
    }

@st.cache_data(show_spinner=False, ttl=3600)
def fetch_trailer(movie_id):
    candidates = []
    if TMDB_API_KEY:
        data = safe_request(f"https://api.themoviedb.org/3/movie/{movie_id}/videos?api_key={TMDB_API_KEY}") or {}
        videos = sorted(data.get("results", []), key=lambda video: not video.get("official"))
        candidates.extend(v.get("key") for v in videos
                          if v.get("type") == "Trailer" and v.get("site") == "YouTube")
    if not any(valid_video_id(key) for key in candidates):
        imdb_id = poster_index().get(int(movie_id))
        if imdb_id:
            try:
                response = requests.get(f"https://v3-cinemeta.strem.io/meta/movie/{imdb_id}.json", timeout=4)
                response.raise_for_status()
                meta = response.json().get("meta", {})
                candidates.extend(t.get("source") for t in meta.get("trailers", [])
                                  if t.get("type", "Trailer").lower() == "trailer")
                candidates.extend(t.get("ytId") for t in meta.get("trailerStreams", []))
            except (requests.RequestException, ValueError):
                pass
    for key in candidates:
        if valid_video_id(key):
            return f"https://www.youtube.com/watch?v={key}"
    return None

def valid_video_id(key):
    return isinstance(key, str) and re.fullmatch(r"[A-Za-z0-9_-]{11}", key)

@st.cache_data(show_spinner=False)
def get_director_info(movie_id):
    url = f"https://api.themoviedb.org/3/movie/{movie_id}/credits?api_key={TMDB_API_KEY}"
    data = safe_request(url)
    if not data:
        return None

    crew = data.get("crew", [])
    director_obj = next((c for c in crew if c.get("job") == "Director"), None)
    if not director_obj:
        return None

    director_id = director_obj.get("id")
    director_name = director_obj.get("name") or ""
    tmdb_url = f"https://www.themoviedb.org/person/{director_id}" if director_id else None

    imdb_url = None
    if director_id:
        ex_url = f"https://api.themoviedb.org/3/person/{director_id}/external_ids?api_key={TMDB_API_KEY}"
        ex = safe_request(ex_url)
        if ex:
            imdb_id = ex.get("imdb_id")
            if imdb_id:
                imdb_url = f"https://www.imdb.com/name/{imdb_id}"

    movies_list = get_director_movies(director_name) if director_name else []

    return {
        "name": director_name,
        "tmdb": tmdb_url,
        "imdb": imdb_url,
        "movies": movies_list,
    }

# Recommendation lab
def rank_movies(seeds, diversity, limit=10):
    # Rank only unseen titles. Greedy MMR balances seed affinity and redundancy.
    scores = np.mean(np.asarray(cosine_sim)[seeds], axis=0)
    order = np.argsort(-scores, kind="stable")
    pool = [int(i) for i in order if i not in seeds][:100]
    chosen = []
    while pool and len(chosen) < limit:
        affinity = scores[pool]
        if chosen and diversity:
            redundancy = np.asarray(cosine_sim)[np.ix_(pool, chosen)].max(axis=1)
            affinity = (1 - diversity) * affinity - diversity * redundancy
        chosen.append(pool.pop(int(np.argmax(affinity))))
    results = movies.iloc[chosen].copy()
    results["affinity"] = scores[chosen]
    seed_tags = set().union(*(extract_tags(movies.iloc[i]["tags"]) for i in seeds))
    results["shared"] = [sorted(seed_tags.intersection(extract_tags(tags)))[:4]
                         for tags in results["tags"]]
    return results, chosen

def clear_results():
    st.session_state.recommendations = None
    st.session_state.popup_movie_id = None
    st.session_state.pop("ranking_info", None)

show_html_banner()
for key in ["popup_movie_id", "recommendations", "watchlist"]:
    if key not in st.session_state:
        st.session_state[key] = [] if key == "watchlist" else None

mode = st.radio("Discover movies", ["By Movie Name", "Taste Blend", "By Genre"],
                horizontal=True, on_change=clear_results)
if mode == "By Genre":
    selected_tag = st.selectbox("Genre or keyword", all_tags, on_change=clear_results)
    if st.button("Find Movies"):
        mask = movies["tags"].apply(lambda value: selected_tag.lower() in extract_tags(value))
        st.session_state.recommendations = movies[mask].head(10)
else:
    positions = range(len(movies))
    titles = movies["title"].tolist()
    if mode == "By Movie Name":
        seeds = [st.selectbox("Choose a movie:", positions, format_func=titles.__getitem__,
                              on_change=clear_results)]
    else:
        defaults = [titles.index(t) for t in ("Avatar", "Inception") if t in titles]
        seeds = st.multiselect("Blend 2–5 favorites", positions, default=defaults,
                               format_func=titles.__getitem__, max_selections=5, on_change=clear_results)
    style = st.radio("Recommendation style", ["Closest matches", "More variety"],
                     horizontal=True, on_change=clear_results)
    if st.button("Recommend", disabled=mode == "Taste Blend" and len(seeds) < 2):
        weight = 0.35 if style == "More variety" else 0.0
        results, chosen = rank_movies(seeds, weight)
        st.session_state.recommendations = results
        similarities = np.asarray(cosine_sim)[np.ix_(chosen, chosen)]
        pair_scores = similarities[np.triu_indices(len(chosen), 1)]
        st.session_state.ranking_info = (", ".join(titles[i] for i in seeds),
                                         float(pair_scores.mean()) if pair_scores.size else 0)

# DISPLAY RECOMMENDATIONS
if st.session_state.recommendations is not None:
    recs = st.session_state.recommendations.reset_index(drop=True)
    st.write("### 🎯 Recommended Movies")

    if "ranking_info" in st.session_state:
        seed_names, overlap = st.session_state.ranking_info
        with st.expander("How were these movies ranked?"):
            st.write(f"Based on {seed_names}. Each match score is the average cosine similarity to your selected titles.")
            st.write("More variety reranks the closest 100 candidates, balancing similarity to your favorites against similarity to films already selected.")
            st.caption(f"Catalog: {len(movies):,} entries · Mean similarity between these results: {overlap:.3f}. Lower values indicate a more varied list.")
    for i in range(0, len(recs), 5):
        cols = st.columns(5)
        for col, j in zip(cols, range(i, i + 5)):
            if j < len(recs):
                row = recs.iloc[j]
                poster = fetch_poster(row["movie_id"])
                with col:
                    if poster:
                        st.markdown(f'<img src="{poster}" alt="Movie poster" loading="lazy" width="150" height="225" style="max-width:100%;object-fit:cover;border-radius:6px">', unsafe_allow_html=True)
                    else:
                        st.caption("Poster unavailable")
                    st.write(f"**{row['title']}**")
                    if "affinity" in row:
                        st.caption(f"Match score {row['affinity']:.3f}")
                        if row["shared"]:
                            st.caption("Shared tags · " + ", ".join(row["shared"]))
                    if st.button("More About", key=f"more_{row['movie_id']}"):
                        st.session_state.popup_movie_id = row["movie_id"]

# FIXED MOVIE DETAILS POPUP 

if st.session_state.popup_movie_id:
    movie_id = st.session_state.popup_movie_id
    details = fetch_movie_details(movie_id)

    poster = fetch_poster(movie_id) or None
    trailer = fetch_trailer(movie_id)
    trailer_embed = convert_to_embed(trailer)

    st.markdown("<div class='movie-box'>", unsafe_allow_html=True)

    LANGUAGE_MAP = {
        "en": "English", "hi": "Hindi", "fr": "French", "de": "German",
        "es": "Spanish", "it": "Italian", "ja": "Japanese", "ko": "Korean",
        "zh": "Chinese", "ru": "Russian", "ta": "Tamil", "te": "Telugu", "ml": "Malayalam", "kn": "Kannada"
    }

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("""
    <h2 id="movie_details_section" style="text-align:center;">Movie Details</h2>
    """, unsafe_allow_html=True)

    st.markdown(f"## 🎬 {details['title']}")

    if poster:
        st.image(poster, width=250)

    st.write(f"**⭐ Rating:** {details['rating']}")
    st.write(f"**📅 Release:** {details['release']}")
    st.write(f"**🎭 Genres:** {details['genres']}")

    lang_code = details.get('original_language', 'N/A')
    st.write(f"**🌐 Language:** {LANGUAGE_MAP.get(lang_code, lang_code)}")

    # Director info
    director = get_director_info(movie_id)
    if director:
        st.markdown(
            f"🎬<strong> Director:</strong> <a href='{director['tmdb']}' target='_blank'>{director['name']}</a>",
            unsafe_allow_html=True
        )

    # Overview
    st.write("### 📖 Overview")
    st.write(details["overview"] or "No overview available.")

    # More Information
    st.markdown(
        f"""
        <h4> For More Information:</h4>
        <a href="https://www.themoviedb.org/movie/{movie_id}" target="_blank">TMDB Page</a>
        """,
        unsafe_allow_html=True,
    )

    # Trailer
    st.write("### 🎞 Trailer")
    if trailer_embed:
        st.video(trailer)
        st.link_button("Watch trailer on YouTube", trailer)
    else:
        year = str(details.get("release", ""))[:4]
        query = " ".join(filter(None, [details["title"], year if year.isdigit() else "", "official movie trailer"]))
        st.link_button("Find official trailer on YouTube", "https://www.youtube.com/results?" + urlencode({"search_query": query}))

    # Links
    title_q = details["title"].replace(" ", "+")
    st.write("### 🔗 Direct Links")
    st.markdown(
        f"""
        <ul>
            <li><a href="https://www.imdb.com/find?q={title_q}" target="_blank">IMDB Search</a></li>
            <li><a href="https://www.themoviedb.org/movie/{movie_id}" target="_blank">TMDB Page</a></li>
            <li><a href="https://www.google.com/search?q=watch+{title_q}+online" target="_blank">Watch Online</a></li>
            <li><a href="https://www.youtube.com/results?search_query={title_q}+full+movie" target="_blank">YouTube Search</a></li>
            <li><a href="https://www.netflix.com/search?q={title_q}" target="_blank">Netflix Search</a></li>
            <li><a href="https://www.primevideo.com/search?phrase={title_q}" target="_blank">Amazon Prime</a></li>
        </ul>
        """,
        unsafe_allow_html=True,
    )

    # Watchlist
    if st.button("➕ Add to Watchlist"):
        if movie_id not in [m["movie_id"] for m in st.session_state.watchlist]:
            st.session_state.watchlist.append(
                {"movie_id": movie_id, "title": details["title"], "poster": poster}
            )
            st.success("Added to Watchlist!")
        else:
            st.info("Already in Watchlist.")

    st.markdown("</div>", unsafe_allow_html=True)

# SIDEBAR WATCHLIST
st.sidebar.header("🎯 Your Watchlist")

if not st.session_state.watchlist:
    st.sidebar.write("No movies added.")
else:
    new_list = []
    for item in st.session_state.watchlist:
        st.sidebar.markdown(f"**{item['title']}**")
        if item["poster"]:
            st.sidebar.image(item["poster"], width=120)

        if st.sidebar.button("Remove", key=f"rm_{item['movie_id']}"):
            continue
        new_list.append(item)
    st.session_state.watchlist = new_list
