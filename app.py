import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence
from urllib.parse import quote_plus

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit_authenticator as stauth
from scipy import sparse


BASE_DIR = Path(__file__).resolve().parent
DATA_MEDIUM = BASE_DIR / "data" / "processed_large"
SESSION_DB = BASE_DIR / "data" / "session_logs.db"


@st.cache_data(show_spinner=True)
def load_medium_data() -> Dict[str, pd.DataFrame]:
    movie_sessions = pd.read_parquet(DATA_MEDIUM / "movie_sessions.parquet")[["user_id", "movie_id"]]
    movie_sessions["movie_id"] = movie_sessions["movie_id"].astype(int)

    spotify_cols = ["user_id", "track_id", "artist_id"]
    optional_cols = ["track_name", "artist_name"]
    df_spotify = pd.read_parquet(DATA_MEDIUM / "spotify_sessions.parquet")
    missing_cols = [col for col in spotify_cols if col not in df_spotify.columns]
    if missing_cols:
        raise ValueError(f"Spotify sessions missing columns: {missing_cols}")
    spotify_sessions = df_spotify[spotify_cols + [c for c in optional_cols if c in df_spotify.columns]].copy()
    spotify_sessions["track_id"] = spotify_sessions["track_id"].astype(str)

    movie_meta = pd.read_parquet(DATA_MEDIUM / "movie_metadata.parquet").drop_duplicates(subset=["movie_id"]).fillna("")
    if "poster_url" not in movie_meta.columns or movie_meta["poster_url"].eq("").all():
        movie_meta["poster_url"] = movie_meta["title"].apply(
            lambda title: f"https://placehold.co/200x300?text={quote_plus((title or 'Movie')[:18])}"
        )
    movie_lookup = movie_meta.set_index("movie_id").to_dict(orient="index")

    track_group_cols = ["track_id"]
    if "track_name" in spotify_sessions.columns:
        track_group_cols.append("track_name")
    if "artist_name" in spotify_sessions.columns:
        track_group_cols.append("artist_name")

    track_popularity = (
        spotify_sessions.groupby(track_group_cols).size().reset_index(name="plays").sort_values("plays", ascending=False)
    )
    track_popularity["track_id"] = track_popularity["track_id"].astype(str)
    def _display(row):
        name = row.get("track_name") or row["track_id"]
        artist = row.get("artist_name")
        return f"{name} – {artist}" if artist else name

    track_popularity["display_name"] = track_popularity.apply(_display, axis=1)
    track_popularity["image_url"] = track_popularity["display_name"].apply(
        lambda name: f"https://placehold.co/200x200?text={quote_plus(name[:18])}"
    )
    track_lookup = track_popularity.set_index("track_id").to_dict(orient="index")
    track_metadata_path = DATA_MEDIUM / "track_metadata.parquet"
    if track_metadata_path.exists():
        metadata = pd.read_parquet(track_metadata_path)
        metadata = metadata.drop_duplicates(subset=["track_id"])
        metadata["track_id"] = metadata["track_id"].astype(str)
        metadata = metadata.set_index("track_id")
        for track_id, info in metadata.to_dict(orient="index").items():
            track_lookup.setdefault(track_id, {})
            track_lookup[track_id].update({k: v for k, v in info.items() if pd.notna(v)})

    movie_counts = movie_sessions["movie_id"].value_counts()
    track_counts = spotify_sessions["track_id"].value_counts()

    personalized_movie_recs = {}
    for fname in ("recs_hybrid_all.json", "recs_hybrid.json", "recs_val.json", "recs_model.json"):
        path = DATA_MEDIUM / fname
        if path.exists():
            personalized_movie_recs = json.loads(path.read_text())
            break

    sasrec_recs = {}
    sasrec_path = DATA_MEDIUM / "recs_sasrec.json"
    if sasrec_path.exists():
        sasrec_recs = json.loads(sasrec_path.read_text())

    enriched_path = DATA_MEDIUM / "link_candidates_enriched.parquet"
    movie_explanations: Dict[int, str] = {}
    explanations_json = DATA_MEDIUM / "movie_explanations.json"
    if explanations_json.exists():
        parsed = json.loads(explanations_json.read_text())
        movie_explanations = {int(k): v for k, v in parsed.items()}
    elif enriched_path.exists():
        enriched = pd.read_parquet(enriched_path)
        enriched = enriched.dropna(subset=["movie_id"]).drop_duplicates(subset=["movie_id"])
        col = "evidence_summary" if "evidence_summary" in enriched.columns else "reason"
        movie_explanations = dict(zip(enriched["movie_id"].astype(int), enriched[col]))

    tfidf_vectorizer = None
    tfidf_matrix = None
    tfidf_ids: List[int] = []
    vectorizer_path = DATA_MEDIUM / "movie_tfidf_vectorizer.joblib"
    matrix_path = DATA_MEDIUM / "movie_tfidf.npz"
    if vectorizer_path.exists() and matrix_path.exists():
        stored = joblib.load(vectorizer_path)
        tfidf_vectorizer = stored["vectorizer"]
        tfidf_ids = stored["movie_ids"]
        tfidf_matrix = sparse.load_npz(matrix_path)

    popularity_path = DATA_MEDIUM / "movie_popularity.json"
    movie_popularity = {}
    if popularity_path.exists():
        movie_popularity = {int(k): v for k, v in json.loads(popularity_path.read_text()).items()}
    tail_threshold = 50

    return {
        "movie_sessions": movie_sessions,
        "spotify_sessions": spotify_sessions,
        "movie_meta": movie_meta,
        "movie_lookup": movie_lookup,
        "track_lookup": track_lookup,
        "movie_popularity": movie_counts,
        "track_popularity": track_counts,
        "personalized_movie_recs": personalized_movie_recs,
        "sasrec_recs": sasrec_recs,
        "movie_explanations": movie_explanations,
        "tfidf_vectorizer": tfidf_vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "tfidf_ids": tfidf_ids,
        "movie_popularity": movie_popularity,
        "tail_threshold": tail_threshold,
    }


def init_session_db() -> None:
    SESSION_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(SESSION_DB)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS session_events (user TEXT, ts TEXT, mode TEXT, movies TEXT, tracks TEXT)"
    )
    conn.close()


def log_session_event(username: str, mode: str, movies: Sequence[str], tracks: Sequence[str]) -> None:
    conn = sqlite3.connect(SESSION_DB)
    conn.execute(
        "INSERT INTO session_events VALUES (?,?,?,?,?)",
        (username, datetime.utcnow().isoformat(), mode, ";".join(movies), ";".join(tracks)),
    )
    conn.commit()
    conn.close()


def fetch_session_history(username: str, limit: int = 5) -> List[Dict[str, str]]:
    conn = sqlite3.connect(SESSION_DB)
    rows = conn.execute(
        "SELECT ts, mode, movies, tracks FROM session_events WHERE user=? ORDER BY ts DESC LIMIT ?",
        (username, limit),
    ).fetchall()
    conn.close()
    history = []
    for ts, mode, movies, tracks in rows:
        history.append(
            {
                "timestamp": ts,
                "mode": mode,
                "movies": movies.split(";") if movies else [],
                "tracks": tracks.split(";") if tracks else [],
            }
        )
    return history


def recommend_movies_from_music(
    selected_tracks: Sequence[str],
    data: Dict[str, pd.DataFrame],
    top_k: int = 10,
) -> List[Dict[str, str]]:
    spotify_sessions = data["spotify_sessions"]
    movie_sessions = data["movie_sessions"]
    movie_lookup = data["movie_lookup"]
    movie_explanations = data.get("movie_explanations", {})
    personalized = data.get("personalized_movie_recs", {})
    sasrec_recs = data.get("sasrec_recs", {})
    sasrec_weight = 0.25
    popularity = data.get("movie_popularity", {})
    tail_threshold = data.get("tail_threshold", 50)
    serendipity_slots = 3

    tfidf_vectorizer = data.get("tfidf_vectorizer")
    tfidf_matrix = data.get("tfidf_matrix")
    tfidf_ids = data.get("tfidf_ids") or []

    tfidf_scores: Dict[str, float] = {}
    if tfidf_vectorizer is not None and tfidf_matrix is not None and selected_tracks:
        spotify_sessions = data["spotify_sessions"]
        track_meta = spotify_sessions[spotify_sessions["track_id"].isin(selected_tracks)][["track_name", "artist_name"]]
        text = " ".join((track_meta["track_name"].fillna("") + " " + track_meta["artist_name"].fillna("")).tolist())
        if text.strip():
            query_vec = tfidf_vectorizer.transform([text])
            sims = (query_vec @ tfidf_matrix.T).toarray()[0]
            scored = sorted(zip(tfidf_ids, sims), key=lambda kv: kv[1], reverse=True)
            for movie_id, score in scored[: top_k * 3]:
                tfidf_scores[str(movie_id)] = score

    tail_candidates: Dict[str, float] = {}

    if selected_tracks:
        users = spotify_sessions[spotify_sessions["track_id"].isin(selected_tracks)]["user_id"].unique()
        aggregated: Dict[str, float] = {}
        for uid in users:
            user_key = str(int(uid))
            recs = personalized.get(user_key)
            if not recs:
                continue
            for rank, movie_id in enumerate(recs[: top_k * 2], start=1):
                aggregated[movie_id] = aggregated.get(movie_id, 0.0) + (top_k * 2 - rank + 1)
            sas = sasrec_recs.get(user_key)
            if sas:
                for rank, movie_id in enumerate(sas[: top_k * 2], start=1):
                    aggregated[movie_id] = aggregated.get(movie_id, 0.0) + sasrec_weight * (top_k * 2 - rank + 1)
        for movie_id, tfidf_score in tfidf_scores.items():
            aggregated[movie_id] = aggregated.get(movie_id, 0.0) + tfidf_score * top_k
        if aggregated:
            sorted_items = sorted(aggregated.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        else:
            candidate_movies = movie_sessions[movie_sessions["user_id"].isin(users)]
            sorted_items = candidate_movies["movie_id"].value_counts().head(top_k).items()
    else:
        sorted_items = sorted(popularity.items(), key=lambda kv: kv[1], reverse=True)[:top_k]

    for movie_id, score in tfidf_scores.items():
        if popularity.get(int(movie_id), 0) <= tail_threshold:
            tail_candidates[movie_id] = score

    recs = []
    seen = set()
    for movie_id, score in sorted_items:
        meta = movie_lookup.get(int(movie_id))
        if not meta:
            continue
        reason = movie_explanations.get(int(movie_id))
        if not reason:
            reason = "Popular overall" if not selected_tracks else "Listened-to tracks often lead to this movie"
        seen.add(str(movie_id))
        recs.append(
            {
                "id": str(movie_id),
                "title": meta.get("title") or f"Movie {movie_id}",
                "genres": meta.get("genres") or "Unknown",
                "poster_url": meta.get("poster_url"),
                "reason": reason,
                "score": str(int(score)),
                "serendipity": False,
            }
        )

    tail_sorted = sorted(tail_candidates.items(), key=lambda kv: kv[1], reverse=True)
    injected = 0
    for movie_id, score in tail_sorted:
        if injected >= serendipity_slots or len(recs) >= top_k:
            break
        if movie_id in seen:
            continue
        meta = movie_lookup.get(int(movie_id))
        if not meta:
            continue
        recs.append(
            {
                "id": str(movie_id),
                "title": meta.get("title") or f"Movie {movie_id}",
                "genres": meta.get("genres") or "Unknown",
                "poster_url": meta.get("poster_url"),
                "reason": "Content-similar hidden gem",
                "score": str(float(score)),
                "serendipity": True,
            }
        )
        seen.add(movie_id)
        injected += 1

    recs = recs[:top_k]
    return recs


def recommend_music_from_movies(
    selected_movies: Sequence[int],
    data: Dict[str, pd.DataFrame],
    top_k: int = 10,
) -> List[Dict[str, str]]:
    movie_sessions = data["movie_sessions"]
    spotify_sessions = data["spotify_sessions"]
    track_lookup = data["track_lookup"]

    if selected_movies:
        users = movie_sessions[movie_sessions["movie_id"].isin(selected_movies)]["user_id"].unique()
        candidate_tracks = spotify_sessions[spotify_sessions["user_id"].isin(users)]
        counts = candidate_tracks["track_id"].value_counts().head(top_k)
    else:
        counts = data["track_popularity"].head(top_k)

    recs = []
    for track_id, score in counts.items():
        meta = track_lookup.get(str(track_id))
        display_name = meta.get("display_name") if meta else f"Track {track_id}"
        image_url = meta.get("image_url") if meta else f"https://placehold.co/200x200?text={quote_plus(display_name[:18])}"
        reason = "Popular overall" if not selected_movies else "Frequently streamed by fans of your chosen movies"
        recs.append(
            {
                "id": str(track_id),
                "title": display_name,
                "poster_url": image_url,
                "reason": reason,
                "score": str(int(score)),
            }
        )
    return recs


def render_recommendations(
    title: str,
    recs: List[Dict[str, str]],
    is_movie: bool,
    popularity: Dict[int, int] | None = None,
    tail_threshold: int = 50,
) -> None:
    st.subheader(title)
    cols = st.columns(2)
    if not recs:
        st.info("No recommendations yet. Please pick a few favorites.")
        return
    for idx, rec in enumerate(recs):
        with cols[idx % 2]:
            st.image(rec["poster_url"], width=180)
            st.markdown(f"**{rec['title']}**")
            if is_movie:
                genre_text = rec.get("genres", "")
                st.caption(genre_text)
                if popularity is not None:
                    count = popularity.get(int(rec["id"]))
                    if count is not None and count <= tail_threshold:
                        st.caption("🌱 Hidden gem (low exposure)")
            st.write(rec.get("reason", ""))


def main() -> None:
    st.set_page_config(page_title="Tune2Stream Demo", layout="wide")
    st.title("Tune2Stream Cross-Domain Demo")
    st.write("Select your favorites and get real-time music ↔ movie recommendations.")

    init_session_db()
    credentials = {
        "usernames": {
            "demo_user": {
                "name": "Demo User",
                "password": "pbkdf2:sha256:260000$CsgGAaHo9dZYkTfL$cfd9b90293cb7c5ca9e7038a1a996a96f2ef749398a422a2f51ac3aaee47cebb",
            }
        }
    }
    authenticator = stauth.Authenticate(credentials, "t2s_cookie", "t2s_signature", cookie_expiry_days=7)
    name, authentication_status, username = authenticator.login("Login", "sidebar")
    if authentication_status:
        st.sidebar.success(f"Welcome, {name}")
        authenticator.logout("Logout", "sidebar")
    elif authentication_status is False:
        st.sidebar.error("Invalid username/password")
        st.stop()
    else:
        st.sidebar.info("Please log in to start.")
        st.stop()

    data = load_medium_data()

    mode = st.radio(
        "What do you want?",
        ["Movies from Music", "Music from Movies", "Both"],
        horizontal=True,
    )

    movie_options = data["movie_meta"].sort_values("title").head(500)["movie_id"].tolist()
    movie_display_map = data["movie_meta"].set_index("movie_id")["title"].to_dict()
    selected_movies = st.multiselect(
        "Pick favorite movies",
        movie_options,
        format_func=lambda mid: movie_display_map.get(mid, f"Movie {mid}"),
    )

    track_df = pd.DataFrame.from_dict(data["track_lookup"], orient="index").reset_index().rename(columns={"index": "track_id"})
    track_df = track_df.sort_values("plays", ascending=False).head(500)
    track_ids = track_df["track_id"].tolist()
    track_display_map = track_df.set_index("track_id")["display_name"].to_dict()
    selected_tracks = st.multiselect(
        "Pick favorite tracks/artists",
        track_ids,
        format_func=lambda tid: track_display_map.get(tid, f"Track {tid[-6:]}"),
    )

    if st.button("Generate Recommendations", use_container_width=True):
        with st.spinner("Crunching cross-domain magic..."):
            movie_recs, music_recs = [], []
            if mode in ("Movies from Music", "Both"):
                movie_recs = recommend_movies_from_music(selected_tracks, data)
            if mode in ("Music from Movies", "Both"):
                music_recs = recommend_music_from_movies(selected_movies, data)

            if mode in ("Movies from Music", "Both"):
                render_recommendations(
                    "Movies you might enjoy",
                    movie_recs,
                    is_movie=True,
                    popularity=data.get("movie_popularity"),
                    tail_threshold=data.get("tail_threshold", 50),
                )
            if mode in ("Music from Movies", "Both"):
                render_recommendations("Music you might enjoy", music_recs, is_movie=False)

            log_session_event(
                username,
                mode,
                [movie_display_map.get(mid, str(mid)) for mid in selected_movies],
                [track_display_map.get(tid, tid) for tid in selected_tracks],
            )

    history = fetch_session_history(username)
    if history:
        with st.expander("Recent Session Activity"):
            for event in history:
                st.write(f"{event['timestamp']} – Mode: {event['mode']}")
                st.caption(f"Movies: {', '.join(event['movies']) or 'None'}")
                st.caption(f"Tracks: {', '.join(event['tracks']) or 'None'}")


if __name__ == "__main__":
    main()
