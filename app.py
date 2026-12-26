
import streamlit as st
import pandas as pd
import requests
import pickle
from html import escape
from urllib.parse import urlencode, quote_plus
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
    posters = "".join(
        f'<img src="{url}" alt="" width="105" height="158">'
        for movie_id in (157336, 27205, 19995) if (url := fetch_poster(movie_id))
    )
    st.html(f"""
    <style>
    .stMainBlockContainer {{max-width: 1320px; padding-top: 3.5rem;}}
    .cinema-hero {{position:relative; overflow:hidden; isolation:isolate; display:flex;
        align-items:center; min-height:180px; padding:clamp(20px,4vw,48px);
        border:1px solid #34394a; border-radius:18px; background:linear-gradient(105deg,#171a28,#29253b);}}
    .cinema-hero h1 {{color:#faf5eb; font:600 clamp(2.2rem,5vw,4.3rem)/1.05 Georgia,serif;
        letter-spacing:-.045em; padding:0; margin:0 0 12px;}}
    .cinema-hero p {{color:#dfdce8; margin:0; max-width:40ch;}}
    .cinema-art {{position:absolute; right:3%; top:-8%; display:flex; gap:8px;
        transform:rotate(9deg); z-index:-1; opacity:.75;}}
    .cinema-art img {{width:clamp(80px,8vw,130px);height:auto;aspect-ratio:2/3;object-fit:cover;border-radius:7px;}}
    .film-poster,.film-placeholder {{width:100%;aspect-ratio:2/3;object-fit:cover;
        border-radius:9px;background:#242631;display:block;}}
    .film-placeholder {{display:grid;place-items:center;color:#d7d4de;}}
    @media(max-width:1050px) {{.cinema-art {{opacity:.2;right:-6%;}}}}
    @media(max-width:640px) {{.cinema-art {{display:none;}} .cinema-hero {{min-height:145px;}}
        .film-poster,.film-placeholder {{max-width:220px;}}}}
    </style>
    <header class="cinema-hero"><div><h1>Movie Discovery</h1>
    <p>Find your next film from {len(movies):,} catalog entries.</p></div>
    <div aria-hidden="true" class="cinema-art">{posters}</div></header>
    """)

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

@st.dialog("Film details", width="large")
def open_film(movie_id):
    details = fetch_movie_details(movie_id)
    poster = fetch_poster(movie_id)
    LANGUAGE_MAP = {
        "en": "English", "hi": "Hindi", "fr": "French", "de": "German",
        "es": "Spanish", "it": "Italian", "ja": "Japanese", "ko": "Korean",
        "zh": "Chinese", "ru": "Russian", "ta": "Tamil", "te": "Telugu", "ml": "Malayalam", "kn": "Kannada"
    }


    st.subheader(details["title"])
    cover, info = st.columns([1, 2])
    with cover:
        if poster:
            st.image(poster, width=180)
    with info:
        st.write(f"**Rating** · {details['rating']}")
        st.write(f"**Release** · {details['release']}")
        st.write(f"**Genres** · {details['genres']}")
        language = details["original_language"]
        st.write(f"**Original language** · {LANGUAGE_MAP.get(language, language)}")
        director = get_director_info(movie_id)
        if director:
            st.write(f"**Director** · {director['name']}")
    st.write(details["overview"] or "No overview available.")
    saved = any(item["movie_id"] == movie_id for item in st.session_state.watchlist)
    if st.button("Saved to watchlist" if saved else "Save to watchlist", disabled=saved,
                 type="primary", key=f"save_{movie_id}"):
        st.session_state.watchlist.append(dict(movie_id=movie_id, title=details["title"], poster=poster))
        st.rerun()
    with st.expander("Trailer and viewing links"):
        trailer = fetch_trailer(movie_id)
        title = quote_plus(details["title"])
        if trailer:
            st.video(trailer)
            st.link_button("Watch trailer on YouTube", trailer)
        else:
            st.link_button("Find official trailer on YouTube", f"https://www.youtube.com/results?search_query={title}+official+trailer")
        st.markdown(f"[TMDB](https://www.themoviedb.org/movie/{movie_id}) · [IMDb](https://www.imdb.com/find?q={title}) · [Watch online](https://www.google.com/search?q=watch+{title}+online) · [Netflix](https://www.netflix.com/search?q={title}) · [Prime Video](https://www.primevideo.com/search?phrase={title}) · [YouTube](https://www.youtube.com/results?search_query={title}+full+movie)")

def clear_results():
    st.session_state.recommendations = None
    st.session_state.popup_movie_id = None
    st.session_state.pop("ranking_info", None)

show_html_banner()
for key in ["popup_movie_id", "recommendations", "watchlist"]:
    if key not in st.session_state:
        st.session_state[key] = [] if key == "watchlist" else None

st.subheader("Explore the catalog")
mode = st.radio("Discover movies", ["By Movie Name", "Taste Blend", "By Genre"],
                horizontal=True, on_change=clear_results)
if mode == "By Genre":
    selected_tag = st.selectbox("Genre or keyword", all_tags, on_change=clear_results)
    if st.button("Find Movies", type="primary"):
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
    if st.button("Recommend", type="primary", disabled=mode == "Taste Blend" and len(seeds) < 2):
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
    st.divider()
    st.subheader("Your recommendations")
    st.caption(f"{len(recs)} films · Open a film for its overview, trailer, and watchlist.")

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
                        st.html(f'<img class="film-poster" src="{poster}" alt="{escape(str(row["title"]), quote=True)} poster" loading="lazy">')
                    else:
                        st.html('<div class="film-placeholder">No poster</div>')
                    st.write(f"**{row['title']}**")
                    metadata = catalog_details().get(str(row["movie_id"]))
                    if metadata:
                        year = re.search(r"\b(?:19|20)\d{2}\b", metadata[1])
                        st.caption(" · ".join(filter(None, [year.group() if year else "", metadata[2].split(",")[0]])))
                    if "affinity" in row:
                        st.caption(f"Match score {row['affinity']:.3f}")
                        if row["shared"]:
                            st.caption("Shared tags · " + ", ".join(row["shared"]))
                    if st.button("View film", key=f"more_{row['movie_id']}"):
                        open_film(row["movie_id"])

# Session watchlist
with st.sidebar:
    st.header("Watchlist")
    saved_films = st.session_state.watchlist
    st.caption(f"{len(saved_films)} saved this session")
    if not saved_films:
        st.write("Open a film and select **Save to watchlist** to keep it here.")
    for item in saved_films:
        st.divider()
        if st.button(item["title"], key=f"view_saved_{item['movie_id']}"):
            open_film(item["movie_id"])
        if st.button("Remove", key=f"rm_{item['movie_id']}"):
            st.session_state.watchlist.remove(item)
            st.rerun()
