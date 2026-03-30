"""
Scoring model that computes demographic genre preferences from the MovieLens 100K dataset,
plus a neural collaborative filtering recommender (NeuralRecommender) that predicts
user-movie ratings via learned embeddings and an MLP.

Reads u.data, u.user, u.item, u.genre, and u.occupation to build weight tables
for individual ages, genders, and profession groups. Age weights use a normal
distribution: when scoring for age=20, users aged 20 contribute the most,
19 and 21 slightly less, 18 and 22 even less, etc.
"""

import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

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


# =========================================================
# NEURAL COLLABORATIVE FILTERING MODEL
# =========================================================

NN_SEED = 42
NN_EMBED_DIM = 32
NN_BATCH_SIZE = 1024
NN_EPOCHS = 20
NN_LEARNING_RATE = 0.001
NN_WEIGHT_DECAY = 1e-5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(NN_SEED)
np.random.seed(NN_SEED)
torch.manual_seed(NN_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(NN_SEED)


class _RatingsDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.users = torch.tensor(df["user_idx"].to_numpy(), dtype=torch.long)
        self.movies = torch.tensor(df["movie_idx"].to_numpy(), dtype=torch.long)
        self.ratings = torch.tensor(df["rating"].to_numpy(), dtype=torch.float32)

    def __len__(self):
        return len(self.ratings)

    def __getitem__(self, idx):
        return self.users[idx], self.movies[idx], self.ratings[idx]


class NeuralRecommender(nn.Module):
    def __init__(self, n_users: int, n_movies: int, emb_dim: int = 32):
        super().__init__()
        self.user_embedding = nn.Embedding(n_users, emb_dim)
        self.movie_embedding = nn.Embedding(n_movies, emb_dim)
        self.user_bias = nn.Embedding(n_users, 1)
        self.movie_bias = nn.Embedding(n_movies, 1)
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim * 2, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )
        self.global_bias = nn.Parameter(torch.tensor([3.5], dtype=torch.float32))
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.user_embedding.weight, std=0.05)
        nn.init.normal_(self.movie_embedding.weight, std=0.05)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.movie_bias.weight)

    def forward(self, user_idx: torch.Tensor, movie_idx: torch.Tensor) -> torch.Tensor:
        user_vec = self.user_embedding(user_idx)
        movie_vec = self.movie_embedding(movie_idx)
        x = torch.cat([user_vec, movie_vec], dim=1)
        out = self.mlp(x).squeeze(1)
        out = (
            out
            + self.global_bias
            + self.user_bias(user_idx).squeeze(1)
            + self.movie_bias(movie_idx).squeeze(1)
        )
        return torch.clamp(out, 1.0, 5.0)


def _train_nn_model():
    """Train the neural recommender on ml-100k and return model + mappings."""
    train_path = DATA_DIR / "u1.base"
    test_path = DATA_DIR / "u1.test"

    if not train_path.exists() or not test_path.exists():
        print("[NN] Training data not found, skipping neural model.")
        return None, {}, {}, {}

    train_df = pd.read_csv(train_path, sep="\t", names=["user_id", "movie_id", "rating", "timestamp"])
    test_df = pd.read_csv(test_path, sep="\t", names=["user_id", "movie_id", "rating", "timestamp"])

    unique_users = sorted(train_df["user_id"].unique())
    unique_movies = sorted(train_df["movie_id"].unique())
    user2idx = {u: i for i, u in enumerate(unique_users)}
    movie2idx = {m: i for i, m in enumerate(unique_movies)}

    for df in (train_df, test_df):
        df["user_idx"] = df["user_id"].map(user2idx)
        df["movie_idx"] = df["movie_id"].map(movie2idx)

    test_df = test_df.dropna(subset=["user_idx", "movie_idx"]).copy()

    for df in (train_df, test_df):
        df["user_idx"] = df["user_idx"].astype(np.int64)
        df["movie_idx"] = df["movie_idx"].astype(np.int64)
        df["rating"] = df["rating"].astype(np.float32)

    n_users = len(unique_users)
    n_movies = len(unique_movies)

    train_loader = DataLoader(_RatingsDataset(train_df), batch_size=NN_BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(_RatingsDataset(test_df), batch_size=NN_BATCH_SIZE, shuffle=False)

    model = NeuralRecommender(n_users, n_movies, NN_EMBED_DIM).to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=NN_LEARNING_RATE, weight_decay=NN_WEIGHT_DECAY)

    best_rmse = float("inf")
    best_state = None

    # Check for cached weights
    weights_path = DATA_DIR / "nn_model.pt"
    if weights_path.exists():
        print("[NN] Loading cached model weights...")
        checkpoint = torch.load(weights_path, map_location=DEVICE, weights_only=True)
        model.load_state_dict(checkpoint)
        print("[NN] Model loaded from cache.")
        return model, user2idx, movie2idx, _load_user_demographics()

    print(f"[NN] Training neural recommender ({NN_EPOCHS} epochs)...")
    for epoch in range(1, NN_EPOCHS + 1):
        model.train()
        total_loss, total_count = 0.0, 0
        for users, movies, ratings_batch in train_loader:
            users, movies, ratings_batch = users.to(DEVICE), movies.to(DEVICE), ratings_batch.to(DEVICE)
            optimizer.zero_grad()
            preds = model(users, movies)
            loss = criterion(preds, ratings_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * ratings_batch.size(0)
            total_count += ratings_batch.size(0)

        # Evaluate on test
        model.eval()
        test_preds, test_targets = [], []
        with torch.no_grad():
            for users, movies, ratings_batch in test_loader:
                users, movies, ratings_batch = users.to(DEVICE), movies.to(DEVICE), ratings_batch.to(DEVICE)
                test_preds.append(model(users, movies).cpu().numpy())
                test_targets.append(ratings_batch.cpu().numpy())
        test_preds = np.concatenate(test_preds)
        test_targets = np.concatenate(test_targets)
        test_rmse = float(np.sqrt(np.mean((test_targets - test_preds) ** 2)))

        if test_rmse < best_rmse:
            best_rmse = test_rmse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(f"  Epoch {epoch:02d} | Loss: {total_loss / total_count:.4f} | Test RMSE: {test_rmse:.4f}")

    if best_state:
        model.load_state_dict(best_state)
        torch.save(best_state, weights_path)
        print(f"[NN] Best test RMSE: {best_rmse:.4f} — weights saved to {weights_path}")

    return model, user2idx, movie2idx, _load_user_demographics()


def _load_user_demographics() -> dict[int, dict]:
    """Load user demographics from u.user: {user_id: {age, gender, occupation}}."""
    users = {}
    with open(DATA_DIR / "u.user", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("|")
            if len(parts) < 4:
                continue
            uid = int(parts[0])
            users[uid] = {
                "age": int(parts[1]),
                "gender": _gender_key(parts[2]),
                "occupation": parts[3],
            }
    return users


# Train on import
NN_MODEL, NN_USER2IDX, NN_MOVIE2IDX, NN_USER_DEMOGRAPHICS = _train_nn_model()

# Reverse mapping: movie_idx -> movie_id
NN_IDX2MOVIE = {v: k for k, v in NN_MOVIE2IDX.items()} if NN_MOVIE2IDX else {}


def nn_predict_rating(user_id: int, movie_id: int) -> float | None:
    """Predict rating for a specific user_id and movie_id using the neural model."""
    if NN_MODEL is None:
        return None
    if user_id not in NN_USER2IDX or movie_id not in NN_MOVIE2IDX:
        return None
    NN_MODEL.eval()
    with torch.no_grad():
        u = torch.tensor([NN_USER2IDX[user_id]], dtype=torch.long, device=DEVICE)
        m = torch.tensor([NN_MOVIE2IDX[movie_id]], dtype=torch.long, device=DEVICE)
        pred = NN_MODEL(u, m).item()
    return round(pred, 2)


def nn_predict_for_demographics(
    gender: str, age: int, occupation: str, movie_ids: list[int],
) -> dict[int, float]:
    """
    Predict ratings for a list of movie_ids by finding users that match the
    given demographics and averaging their NN-predicted ratings.

    Returns {movie_id: predicted_rating}.
    """
    if NN_MODEL is None:
        return {}

    # Find matching users — relax criteria progressively
    matching_uids = []
    for uid, info in NN_USER_DEMOGRAPHICS.items():
        if uid not in NN_USER2IDX:
            continue
        if info["gender"] == gender and info["occupation"] == occupation and abs(info["age"] - age) <= 5:
            matching_uids.append(uid)

    # Fallback: match gender + age only
    if len(matching_uids) < 3:
        matching_uids = [
            uid for uid, info in NN_USER_DEMOGRAPHICS.items()
            if uid in NN_USER2IDX and info["gender"] == gender and abs(info["age"] - age) <= 10
        ]

    # Fallback: any users within age range
    if len(matching_uids) < 3:
        matching_uids = [
            uid for uid, info in NN_USER_DEMOGRAPHICS.items()
            if uid in NN_USER2IDX and abs(info["age"] - age) <= 15
        ]

    if not matching_uids:
        return {}

    # Cap at 50 users to keep it fast
    if len(matching_uids) > 50:
        matching_uids = random.sample(matching_uids, 50)

    valid_movie_ids = [mid for mid in movie_ids if mid in NN_MOVIE2IDX]
    if not valid_movie_ids:
        return {}

    NN_MODEL.eval()
    results: dict[int, float] = {}
    with torch.no_grad():
        user_indices = torch.tensor(
            [NN_USER2IDX[uid] for uid in matching_uids], dtype=torch.long, device=DEVICE
        )
        for mid in valid_movie_ids:
            movie_indices = torch.tensor(
                [NN_MOVIE2IDX[mid]] * len(matching_uids), dtype=torch.long, device=DEVICE
            )
            preds = NN_MODEL(user_indices, movie_indices)
            results[mid] = round(float(preds.mean().item()), 2)

    return results
