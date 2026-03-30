import re
import random
import json
import urllib.request
import urllib.parse
import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from imdb import Cinemagoer

logger = logging.getLogger(__name__)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Load films from data/u.item ---

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _load_genres(path: Path) -> list[str]:
    """Parse u.genre file into an ordered list of genre names."""
    genres = {}
    with open(path, encoding="latin-1") as f:
        for line in f:
            line = line.strip()
            if not line or "|" not in line:
                continue
            name, idx = line.rsplit("|", 1)
            genres[int(idx)] = name
    return [genres[i] for i in range(len(genres))]


GENRE_NAMES = _load_genres(DATA_DIR / "u.genre")

# --- Film cover/poster fetching ---

_ia = Cinemagoer()
_cover_cache: dict[str, str | None] = {}


def _fetch_cover_cinemagoer(title: str, year: int) -> str | None:
    """Try cinemagoer's search + get_movie to find a cover URL."""
    try:
        results = _ia.search_movie(f"{title}")
        for m in results[:5]:
            if m.get("year") and abs(m["year"] - year) <= 1:
                _ia.update(m)
                url = m.get("cover url") or m.get("full-size cover url")
                if url:
                    return url
    except Exception as e:
        logger.debug("cinemagoer failed for %s: %s", title, e)
    return None


def _fetch_cover_suggest(title: str, year: int) -> str | None:
    """Fallback: use IMDb's suggest API which returns JSON with poster URLs."""
    try:
        query = re.sub(r"[^\w\s]", "", title).lower().replace(" ", "_")[:20]
        first_char = query[0] if query else "a"
        url = f"https://v2.sg.media-imdb.com/suggestion/{first_char}/{urllib.parse.quote(query)}.json"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        resp = urllib.request.urlopen(req, timeout=5)
        data = json.loads(resp.read())
        for item in data.get("d", []):
            item_year = item.get("y", 0)
            if item_year and abs(item_year - year) <= 1:
                img = item.get("i", {})
                img_url = img.get("imageUrl") if isinstance(img, dict) else None
                if img_url:
                    return img_url
    except Exception as e:
        logger.debug("suggest API failed for %s: %s", title, e)
    return None


def get_cover_url(title: str, year: int) -> str | None:
    """Get cover URL for a film, with caching. Tries cinemagoer first, then suggest API."""
    cache_key = f"{title}|{year}"
    if cache_key in _cover_cache:
        return _cover_cache[cache_key]

    cover = _fetch_cover_cinemagoer(title, year)
    if not cover:
        cover = _fetch_cover_suggest(title, year)

    _cover_cache[cache_key] = cover
    return cover


REASON_TEMPLATES = [
    "Matches your taste for {genre} films",
    "Fans of {genre} with your profile loved this",
    "Highly rated by people like you",
    "Great {genre} pick for your demographic",
    "Similar vibe to films you enjoyed",
    "A {genre} classic you shouldn't miss",
    "Top pick based on your preferences",
    "Perfectly fits your {genre} interests",
]


def _load_films(path: Path) -> list[dict]:
    """Parse u.item file into a list of film dicts."""
    films = []
    with open(path, encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("|")
            if len(parts) < 24:
                continue
            film_id = int(parts[0])
            raw_title = parts[1]
            # Extract year from title like "Toy Story (1995)"
            year_match = re.search(r"\((\d{4})\)", raw_title)
            year = int(year_match.group(1)) if year_match else 0
            title = re.sub(r"\s*\(\d{4}\)\s*$", "", raw_title).strip()
            # Genre flags start at index 5
            genre_flags = parts[5:24]
            genres = [
                GENRE_NAMES[i]
                for i, flag in enumerate(genre_flags)
                if flag == "1" and i < len(GENRE_NAMES)
            ]
            primary_genre = genres[0] if genres else "unknown"
            films.append({
                "id": film_id,
                "title": title,
                "year": year,
                "genre": primary_genre,
                "genres": genres,
            })
    return films


ALL_FILMS = _load_films(DATA_DIR / "u.item")

# Use the first 200 films as the "popular" rating pool,
# and films 200-400 as the recommendation pool.
FILMS = ALL_FILMS[:200]
RECOMMENDATION_POOL = ALL_FILMS[200:400]

from model import (
    DEMOGRAPHIC_GENRE_WEIGHTS, compute_age_weights, _PROF_TO_GROUP as _PROF_LOOKUP,
    nn_predict_for_demographics,
)


def _load_profession_to_group(path: Path) -> dict[str, str]:
    """Load occupations from u.occupation and map each to a scoring group."""
    mapping = {}
    with open(path, encoding="latin-1") as f:
        for line in f:
            prof = line.strip()
            if prof:
                mapping[prof] = _PROF_LOOKUP.get(prof, "other_prof")
    return mapping


PROFESSION_TO_GROUP = _load_profession_to_group(DATA_DIR / "u.occupation")


def _score_films(gender: str, age: int, profession: str, films: list[dict]) -> list[dict]:
    """Score and sort films by demographic relevance."""
    prof_key = PROFESSION_TO_GROUP.get(profession, "other_prof")

    age_w = compute_age_weights(age)
    gender_w = DEMOGRAPHIC_GENRE_WEIGHTS.get(gender, {})
    prof_w = DEMOGRAPHIC_GENRE_WEIGHTS.get(prof_key, {})

    scored = []
    for film in films:
        genre = film["genre"]
        base = 1.0
        # Also consider all genres the film belongs to
        for g in film.get("genres", [genre]):
            base = max(base,
                       age_w.get(g, 1.0) * gender_w.get(g, 1.0) * prof_w.get(g, 1.0))
        score = base + random.uniform(-0.05, 0.05)
        scored.append({**film, "_score": score})

    scored.sort(key=lambda f: f["_score"], reverse=True)
    return scored


def _clean_film(film: dict) -> dict:
    """Remove internal fields and add cover URL before sending to client."""
    result = {k: v for k, v in film.items() if k not in ("_score", "genres")}
    result["cover_url"] = get_cover_url(film["title"], film["year"])
    return result


def _generate_reason(film: dict) -> str:
    template = random.choice(REASON_TEMPLATES)
    return template.format(genre=film["genre"])


# --- Request / Response models ---

class PopularFilmsRequest(BaseModel):
    gender: str
    age: int
    profession: str
    exclude_ids: list[int] = []


class NextFilmRequest(BaseModel):
    gender: str
    age: int
    profession: str
    exclude_ids: list[int] = []


class FilmRating(BaseModel):
    film_id: int
    rating: int  # 1-5


class RecommendRequest(BaseModel):
    gender: str
    age: int
    profession: str
    ratings: list[FilmRating]


# --- Endpoints ---

@app.post("/api/popular-films")
def get_popular_films(req: PopularFilmsRequest):
    """Return top 3 popular films for the user's demographic, excluding already seen IDs."""
    available = [f for f in FILMS if f["id"] not in req.exclude_ids]
    ranked = _score_films(req.gender, req.age, req.profession, available)
    top3 = [_clean_film(f) for f in ranked[:3]]
    return {"films": top3}


@app.post("/api/next-film")
def get_next_film(req: NextFilmRequest):
    """Return the next most popular film not in exclude list."""
    available = [f for f in FILMS if f["id"] not in req.exclude_ids]
    if not available:
        return {"film": None}
    ranked = _score_films(req.gender, req.age, req.profession, available)
    return {"film": _clean_film(ranked[0])}


@app.post("/api/recommendations")
def get_recommendations(req: RecommendRequest):
    """Return 3 AI-recommended films based on user profile, ratings, and neural network predictions."""
    rated_ids = {r.film_id for r in req.ratings}
    high_rated_genres: list[str] = []
    for r in req.ratings:
        if r.rating >= 3:
            film = next((f for f in FILMS if f["id"] == r.film_id), None)
            if film:
                high_rated_genres.extend(film.get("genres", [film["genre"]]))

    # Exclude films the user already rated
    candidates = [f for f in RECOMMENDATION_POOL if f["id"] not in rated_ids]

    # Get neural network predictions for all candidate films
    candidate_ids = [f["id"] for f in candidates]
    nn_predictions = nn_predict_for_demographics(
        req.gender, req.age, req.profession, candidate_ids
    )

    # Score using NN predictions as primary signal, demographic weights as fallback
    ranked = _score_films(req.gender, req.age, req.profession, candidates)

    for film in ranked:
        nn_rating = nn_predictions.get(film["id"])
        if nn_rating is not None:
            # Use NN predicted rating (1-5) normalized to a weight as the primary score
            film["_score"] = nn_rating / 5.0

        # Boost films whose genres overlap with highly-rated genres
        overlap = set(film.get("genres", [film["genre"]])) & set(high_rated_genres)
        if overlap:
            film["_score"] *= 1.0 + 0.15 * len(overlap)

    ranked.sort(key=lambda f: f["_score"], reverse=True)

    results = []
    for f in ranked[:3]:
        results.append({
            **_clean_film(f),
            "reason": _generate_reason(f),
        })

    return {"recommendations": results}
