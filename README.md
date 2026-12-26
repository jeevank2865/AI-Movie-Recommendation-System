# AI Movie Recommendation System

Find films similar to a favorite, blend the tastes behind several favorites, or browse a genre or keyword. The Streamlit app ranks a catalog of **4,809 movie entries** and lets you compare a close-match list with a more varied one.

**[Open the live demo](https://jeevan-movie-recommender.onrender.com)** · [Ranking method](#ranking-method) · [Architecture](#architecture) · [Run locally](#run-locally)

## Try the demo

1. Select **Taste Blend** and keep *Avatar* and *Inception* as the two favorites.
2. Choose **Closest matches**, click **Recommend**, and expand **How were these movies ranked?**
3. Choose **More variety** and click **Recommend** again. Compare the films, shared tags, and mean similarity within each list.
4. Select **View film** to open the details dialog. Use **Trailer and viewing links** for playback and streaming searches, or select **Save to watchlist** to keep the film in the sidebar for this session.

In a live check with those two favorites, mean similarity between the ten recommended films was **0.262** for Closest matches and **0.074** for More variety. The lower value means the second list contained films with less similar metadata. This example measures diversity within one result set. User satisfaction would require separate evaluation.

## Interface

These original project screenshots show the poster grid, movie details, and trailer layout. The live Movie Discovery interface now uses a responsive cinema header, a poster grid with year and genre, and a film details dialog. It also includes Taste Blend, ranking controls, match scores, and shared tags.

![Original desktop dashboard with a watchlist on the left and ten movie posters arranged in two rows](https://github.com/user-attachments/assets/32c7fc84-b5ca-4b3a-8e4e-1ef1ea473430)

<details>
<summary>Movie details and trailer screenshots</summary>

![Movie details view with poster and descriptive metadata](https://github.com/user-attachments/assets/9a896439-eb13-4d36-b047-ee32403ce2e8)

![Trailer section and external movie links](https://github.com/user-attachments/assets/6d3d3835-d35a-4665-9977-915c00e0c525)

</details>

## Discovery modes

| Mode | Input | Result |
| --- | --- | --- |
| By Movie Name | One catalog title | Ten recommendations, with the selected entry excluded |
| Taste Blend | Two to five catalog entries | Ten recommendations ranked against all selected entries |
| By Genre | A genre or keyword from the catalog | Up to ten entries containing the selected tag, in catalog order |

Title-based results show a match score and up to four shared tags when available. Movie cards load posters independently of ranking. The sidebar watchlist is scoped to the current Streamlit session.

## Ranking method

The content-based model represents movie metadata as TF-IDF features. The deployed app loads a precomputed cosine-similarity matrix alongside the catalog. Each matrix position corresponds to the same positional row in the movie table.

- **Closest matches.** For each candidate, average its cosine similarities to the selected favorites. Exclude the selected entries and take the ten highest-scoring candidates.
- **More variety.** Start with the 100 closest eligible candidates. Select the highest-affinity film first. For each subsequent pick, maximize `0.65 × average seed similarity − 0.35 × maximum similarity to an existing pick`. This is maximal marginal relevance (MMR).
- **Explanations.** Each card displays its average similarity to the favorites, even in diversity mode. Shared tags come from the intersection of the candidate’s tags with the combined seed tags. They describe overlap; they are not feature-attribution weights.
- **List diversity.** The ranking panel averages cosine similarity across distinct pairs in the result list. With ten results, that is 45 pairs.

## Architecture

```mermaid
flowchart TD
    UI["Streamlit interface on Render"] --> Mode{"Discovery mode"}
    Model["Cached catalog and similarity matrix"] --> Rank["Average seed similarity"]
    Model --> Tags["Catalog tag filter"]
    Mode -->|Title or blend| Rank
    Mode -->|Genre or keyword| Tags
    Rank --> Style{"Ranking style"}
    Style -->|Closest matches| Cards["Movie cards"]
    Style -->|More variety| MMR["MMR selection"]
    MMR --> Cards
    Tags --> Cards
    Cards --> Details["Movie details and trailer"]
    Details --> Watch["Session watchlist"]
```

| Component | Responsibility |
| --- | --- |
| Python, NumPy, pandas | Load the model artifact, rank catalog rows, and compute list statistics |
| Streamlit | Render controls, cache shared resources, and hold per-session selections and watchlists |
| Local poster index and MetaHub | Map TMDB IDs to IMDb IDs locally, then load poster images in the browser |
| TMDB | Supply optional metadata, credits, and trailer references when an API key is configured |
| Cinemeta and YouTube | Look up an alternate trailer by IMDb ID and offer playback or a title-specific search |
| Render | Host the public Streamlit service and deploy updates from GitHub |

A missing metadata key does not prevent ranking. When detailed metadata is unavailable, the app uses the catalog title and overview. Some films lack a mapped poster or playable trailer.

## Repository structure

| Runtime file | Purpose |
| --- | --- |
| [app.py](app.py) | Streamlit entry point, ranking algorithms, explanations, watchlist, and external lookups |
| [movie_data.pkl](movie_data.pkl) | Serialized movie table and pairwise similarity matrix |
| [data/poster_ids.csv](data/poster_ids.csv) | Local TMDB-to-IMDb identifier mapping used for posters and trailer lookup |
| [.streamlit/config.toml](.streamlit/config.toml) | Dashboard theme and colors |
| [requirements.txt](requirements.txt) | Python dependencies |

## Run locally

Install Git LFS before cloning so the model artifact is downloaded. From a macOS or Linux terminal:

```bash
git lfs install
git clone https://github.com/jeevank2865/AI-Movie-Recommendation-System.git
cd AI-Movie-Recommendation-System
git lfs pull
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). To enable TMDB metadata, set `TMDB_API_KEY` in the process environment before starting Streamlit. On Render, configure it in the service environment settings.

## Deployment

Render runs the app as a Python web service. The build installs dependencies and checks that the movie table and similarity matrix load with matching row counts. The start command binds Streamlit to Render’s assigned port:

```bash
streamlit run app.py --server.address=0.0.0.0 --server.port=$PORT --server.headless=true
```

The service health endpoint is `/_stcore/health`. The free instance can take longer to open after inactivity.

## Data and credits

- [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) — source movie metadata.
- [GroupLens MovieLens datasets](https://grouplens.org/datasets/movielens/) — movie identifier mappings used for poster and trailer lookup.
- [The Movie Database](https://www.themoviedb.org/) — optional movie information and video references.
