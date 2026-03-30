"""
Scoring model that computes demographic genre preferences from the MovieLens 100K dataset.

Reads u.data, u.user, u.item, u.genre, and u.occupation to build weight tables
for individual ages, genders, and profession groups. Age weights use a normal
distribution: when scoring for age=20, users aged 20 contribute the most,
19 and 21 slightly less, 18 and 22 even less, etc.
"""

import math
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# --- Profession grouping ---

_GROUP_RULES = {
    "tech": {"programmer", "engineer", "technician"},
    "creative": {"artist", "writer", "entertainment"},
    "science": {"scientist", "educator", "librarian"},
    "business": {"administrator", "executive", "marketing", "salesman", "lawyer"},
    "service": {"doctor", "healthcare", "homemaker"},
}

_PROF_TO_GROUP = {prof: group for group, profs in _GROUP_RULES.items() for prof in profs}

# Standard deviation for the age normal distribution (in years).
# ~5 means ages within ±10 years have meaningful weight.
AGE_SIGMA = 5.0


def _gender_key(gender: str) -> str:
    if gender == "M":
        return "male"
    if gender == "F":
        return "female"
    return "other"


def _gauss(x: float, mu: float, sigma: float) -> float:
    """Unnormalized Gaussian weight."""
    return math.exp(-0.5 * ((x - mu) / sigma) ** 2)


# --- Loaders ---

def _load_genres(path: Path) -> list[str]:
    genres = {}
    with open(path, encoding="latin-1") as f:
        for line in f:
            line = line.strip()
            if not line or "|" not in line:
                continue
            name, idx = line.rsplit("|", 1)
            genres[int(idx)] = name
    return [genres[i] for i in range(len(genres))]


def _load_occupations(path: Path) -> dict[str, str]:
    mapping = {}
    with open(path, encoding="latin-1") as f:
        for line in f:
            prof = line.strip()
            if prof:
                mapping[prof] = _PROF_TO_GROUP.get(prof, "other_prof")
    return mapping


def _load_users(path: Path, occupation_to_group: dict[str, str]) -> dict[int, dict]:
    """Return {user_id: {age, gender_key, prof_group}}."""
    users = {}
    with open(path, encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("|")
            if len(parts) < 4:
                continue
            uid = int(parts[0])
            age = int(parts[1])
            gender = parts[2]
            occupation = parts[3]
            users[uid] = {
                "age": age,
                "gender_key": _gender_key(gender),
                "prof_group": occupation_to_group.get(occupation, "other_prof"),
            }
    return users


def _load_item_genres(path: Path, genre_names: list[str]) -> dict[int, list[str]]:
    """Return {item_id: [genre_name, ...]}."""
    items = {}
    with open(path, encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("|")
            if len(parts) < 24:
                continue
            item_id = int(parts[0])
            flags = parts[5:24]
            genres = [
                genre_names[i]
                for i, flag in enumerate(flags)
                if flag == "1" and i < len(genre_names)
            ]
            items[item_id] = genres if genres else ["unknown"]
    return items


def _load_ratings(path: Path) -> list[tuple[int, int, int]]:
    """Return [(user_id, item_id, rating), ...]."""
    ratings = []
    with open(path, encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            ratings.append((int(parts[0]), int(parts[1]), int(parts[2])))
    return ratings


# --- Weight computation ---

def _compute_weights(
    ratings: list[tuple[int, int, int]],
    users: dict[int, dict],
    item_genres: dict[int, list[str]],
    genre_names: list[str],
) -> tuple[dict[str, dict[str, float]], dict[int, dict[str, tuple[float, float]]]]:
    """
    Compute genre weights from real rating data.

    Returns:
        segment_weights: {segment_key: {genre: multiplier}} for gender & profession
        age_genre_stats: {age: {genre: (sum_ratings, count)}} raw per-age stats
    """
    # Per-segment (gender, profession) accumulators
    seg_genre_sum: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    seg_genre_cnt: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    # Per-age accumulators
    age_genre_sum: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    age_genre_cnt: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    global_genre_sum: dict[str, float] = defaultdict(float)
    global_genre_cnt: dict[str, int] = defaultdict(int)

    for uid, iid, rating in ratings:
        user = users.get(uid)
        genres = item_genres.get(iid)
        if not user or not genres:
            continue

        user_age = user["age"]
        segments = [user["gender_key"], user["prof_group"]]

        for genre in genres:
            global_genre_sum[genre] += rating
            global_genre_cnt[genre] += 1
            age_genre_sum[user_age][genre] += rating
            age_genre_cnt[user_age][genre] += 1
            for seg in segments:
                seg_genre_sum[seg][genre] += rating
                seg_genre_cnt[seg][genre] += 1

    # Compute global averages
    global_avg: dict[str, float] = {}
    for genre in genre_names:
        cnt = global_genre_cnt.get(genre, 0)
        global_avg[genre] = global_genre_sum[genre] / cnt if cnt > 0 else 3.0

    # Compute per-segment weights (gender + profession only)
    segment_weights: dict[str, dict[str, float]] = {}
    for seg in seg_genre_sum:
        segment_weights[seg] = {}
        for genre in genre_names:
            cnt = seg_genre_cnt[seg].get(genre, 0)
            if cnt < 10:
                segment_weights[seg][genre] = 1.0
                continue
            seg_avg = seg_genre_sum[seg][genre] / cnt
            g_avg = global_avg.get(genre, 3.0)
            if g_avg == 0:
                segment_weights[seg][genre] = 1.0
            else:
                ratio = seg_avg / g_avg
                segment_weights[seg][genre] = max(0.7, min(1.5, ratio))

    # Pack per-age raw stats
    age_stats: dict[int, dict[str, tuple[float, float]]] = {}
    for age in age_genre_sum:
        age_stats[age] = {}
        for genre in genre_names:
            s = age_genre_sum[age].get(genre, 0.0)
            c = age_genre_cnt[age].get(genre, 0)
            age_stats[age][genre] = (s, c)

    return segment_weights, age_stats, global_avg


def _build_all():
    genre_names = _load_genres(DATA_DIR / "u.genre")
    occupation_map = _load_occupations(DATA_DIR / "u.occupation")
    users = _load_users(DATA_DIR / "u.user", occupation_map)
    item_genres = _load_item_genres(DATA_DIR / "u.item", genre_names)
    ratings = _load_ratings(DATA_DIR / "u.data")
    segment_weights, age_stats, global_avg = _compute_weights(
        ratings, users, item_genres, genre_names
    )
    return genre_names, segment_weights, age_stats, global_avg


GENRE_NAMES, SEGMENT_WEIGHTS, AGE_GENRE_STATS, GLOBAL_AVG = _build_all()

# For backwards compat — gender & profession weights keyed by segment name
DEMOGRAPHIC_GENRE_WEIGHTS = SEGMENT_WEIGHTS


def compute_age_weights(target_age: int, sigma: float = AGE_SIGMA) -> dict[str, float]:
    """
    Compute genre weights for a specific age using normal-distribution blending.

    Each nearby age contributes proportionally to exp(-0.5 * ((age - target) / sigma)^2).
    The result is a weighted average of per-age genre ratings, expressed as a
    multiplier relative to the global average.
    """
    weights: dict[str, float] = {}

    for genre in GENRE_NAMES:
        weighted_sum = 0.0
        weighted_cnt = 0.0
        g_avg = GLOBAL_AVG.get(genre, 3.0)

        for age, stats in AGE_GENRE_STATS.items():
            genre_sum, genre_cnt = stats.get(genre, (0.0, 0))
            if genre_cnt == 0:
                continue
            w = _gauss(age, target_age, sigma)
            weighted_sum += w * genre_sum
            weighted_cnt += w * genre_cnt

        if weighted_cnt < 5 or g_avg == 0:
            weights[genre] = 1.0
        else:
            blended_avg = weighted_sum / weighted_cnt
            ratio = blended_avg / g_avg
            weights[genre] = max(0.7, min(1.5, ratio))

    return weights
