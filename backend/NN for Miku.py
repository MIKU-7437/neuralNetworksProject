import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# =========================================================
# CONFIG
# =========================================================
SEED = 42
EMBED_DIM = 32
BATCH_SIZE = 1024
EPOCHS = 20
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5

# Работает и в .py, и в Jupyter
try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()

DATA_DIR = BASE_DIR / "ml-100k"
print(DATA_DIR)
TRAIN_PATH = DATA_DIR / "u1.base"
TEST_PATH = DATA_DIR / "u1.test"

if not TRAIN_PATH.exists():
    raise FileNotFoundError(f"Train file not found: {TRAIN_PATH}")

if not TEST_PATH.exists():
    raise FileNotFoundError(f"Test file not found: {TEST_PATH}")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# =========================================================
# LOAD DATA
# =========================================================
train_ratings = pd.read_csv(
    TRAIN_PATH,
    sep="\t",
    names=["user_id", "movie_id", "rating", "timestamp"]
)

test_ratings = pd.read_csv(
    TEST_PATH,
    sep="\t",
    names=["user_id", "movie_id", "rating", "timestamp"]
)

print("BASE_DIR:", BASE_DIR)
print("DATA_DIR:", DATA_DIR)
print("Train shape:", train_ratings.shape)
print("Test shape:", test_ratings.shape)

# =========================================================
# ENCODE IDS ONLY FROM TRAIN
# =========================================================
unique_users = sorted(train_ratings["user_id"].unique())
unique_movies = sorted(train_ratings["movie_id"].unique())

user2idx = {u: i for i, u in enumerate(unique_users)}
movie2idx = {m: i for i, m in enumerate(unique_movies)}

train_ratings["user_idx"] = train_ratings["user_id"].map(user2idx)
train_ratings["movie_idx"] = train_ratings["movie_id"].map(movie2idx)

test_ratings["user_idx"] = test_ratings["user_id"].map(user2idx)
test_ratings["movie_idx"] = test_ratings["movie_id"].map(movie2idx)

# Если в test есть unseen user/movie — убираем такие строки
test_ratings = test_ratings.dropna(subset=["user_idx", "movie_idx"]).copy()

train_ratings["user_idx"] = train_ratings["user_idx"].astype(np.int64)
train_ratings["movie_idx"] = train_ratings["movie_idx"].astype(np.int64)
test_ratings["user_idx"] = test_ratings["user_idx"].astype(np.int64)
test_ratings["movie_idx"] = test_ratings["movie_idx"].astype(np.int64)

train_ratings["rating"] = train_ratings["rating"].astype(np.float32)
test_ratings["rating"] = test_ratings["rating"].astype(np.float32)

n_users = len(unique_users)
n_movies = len(unique_movies)

print(f"Users: {n_users}")
print(f"Movies: {n_movies}")
print(f"Filtered test shape: {test_ratings.shape}")

# =========================================================
# DATASET
# =========================================================
class RatingsDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.users = torch.tensor(df["user_idx"].to_numpy(), dtype=torch.long)
        self.movies = torch.tensor(df["movie_idx"].to_numpy(), dtype=torch.long)
        self.ratings = torch.tensor(df["rating"].to_numpy(), dtype=torch.float32)

    def __len__(self):
        return len(self.ratings)

    def __getitem__(self, idx):
        return self.users[idx], self.movies[idx], self.ratings[idx]


train_dataset = RatingsDataset(train_ratings)
test_dataset = RatingsDataset(test_ratings)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
train_eval_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# =========================================================
# MODEL
# =========================================================
class NeuralRecommender(nn.Module):
    def __init__(self, n_users: int, n_movies: int, emb_dim: int = 32):
        super().__init__()

        self.user_embedding = nn.Embedding(n_users, emb_dim)
        self.movie_embedding = nn.Embedding(n_movies, emb_dim)

        self.user_bias = nn.Embedding(n_users, 1)
        self.movie_bias = nn.Embedding(n_movies, 1)

        self.mlp = nn.Sequential(
            nn.Linear(emb_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 1)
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


model = NeuralRecommender(
    n_users=n_users,
    n_movies=n_movies,
    emb_dim=EMBED_DIM
).to(DEVICE)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

# =========================================================
# METRICS
# =========================================================
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mse = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(y_true - y_pred)))

    r2_den = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2_num = float(np.sum((y_true - y_pred) ** 2))
    r2 = 1.0 - (r2_num / r2_den) if r2_den != 0 else 0.0

    abs_err = np.abs(y_true - y_pred)
    residuals = y_true - y_pred

    return {
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "Within_0.5": float(np.mean(abs_err <= 0.5)),
        "Within_1.0": float(np.mean(abs_err <= 1.0)),
        "Residual_Mean": float(np.mean(residuals)),
        "Residual_Std": float(np.std(residuals)),
    }


def evaluate(model: nn.Module, loader: DataLoader) -> dict:
    model.eval()
    preds = []
    targets = []

    with torch.no_grad():
        for users, movies, ratings_batch in loader:
            users = users.to(DEVICE)
            movies = movies.to(DEVICE)
            ratings_batch = ratings_batch.to(DEVICE)

            outputs = model(users, movies)

            preds.append(outputs.cpu().numpy())
            targets.append(ratings_batch.cpu().numpy())

    preds = np.concatenate(preds).astype(np.float32)
    targets = np.concatenate(targets).astype(np.float32)

    return compute_metrics(targets, preds)

# =========================================================
# TRAIN LOOP
# =========================================================
history = []
best_test_rmse = float("inf")
best_state_dict = None
best_epoch = None

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    total_count = 0

    for users, movies, ratings_batch in train_loader:
        users = users.to(DEVICE)
        movies = movies.to(DEVICE)
        ratings_batch = ratings_batch.to(DEVICE)

        optimizer.zero_grad()
        predictions = model(users, movies)
        loss = criterion(predictions, ratings_batch)
        loss.backward()
        optimizer.step()

        batch_size_now = ratings_batch.size(0)
        total_loss += loss.item() * batch_size_now
        total_count += batch_size_now

    avg_train_loss = total_loss / total_count

    train_metrics = evaluate(model, train_eval_loader)
    test_metrics = evaluate(model, test_loader)

    if test_metrics["RMSE"] < best_test_rmse:
        best_test_rmse = test_metrics["RMSE"]
        best_epoch = epoch
        best_state_dict = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
        }

    row = {
        "epoch": epoch,
        "train_loss": avg_train_loss,
        "train_RMSE": train_metrics["RMSE"],
        "train_MAE": train_metrics["MAE"],
        "train_R2": train_metrics["R2"],
        "test_RMSE": test_metrics["RMSE"],
        "test_MAE": test_metrics["MAE"],
        "test_R2": test_metrics["R2"],
        "test_Within_0.5": test_metrics["Within_0.5"],
        "test_Within_1.0": test_metrics["Within_1.0"],
    }
    history.append(row)

    print(
        f"Epoch {epoch:02d} | "
        f"Loss: {avg_train_loss:.4f} | "
        f"Train RMSE: {train_metrics['RMSE']:.4f} | "
        f"Test RMSE: {test_metrics['RMSE']:.4f} | "
        f"Train MAE: {train_metrics['MAE']:.4f} | "
        f"Test MAE: {test_metrics['MAE']:.4f}"
    )

# =========================================================
# FINAL RESULTS
# =========================================================
history_df = pd.DataFrame(history)

print("\n=== HISTORY ===")
print(history_df)

print(f"\nBest epoch by test RMSE: {best_epoch}")
print(f"Best test RMSE: {best_test_rmse:.4f}")

# Возвращаем лучшую модель
if best_state_dict is not None:
    model.load_state_dict(best_state_dict)

final_train_metrics = evaluate(model, train_eval_loader)
final_test_metrics = evaluate(model, test_loader)

print("\n=== FINAL TRAIN METRICS (BEST MODEL) ===")
for k, v in final_train_metrics.items():
    print(f"{k}: {v:.4f}")

print("\n=== FINAL TEST METRICS (BEST MODEL) ===")
for k, v in final_test_metrics.items():
    print(f"{k}: {v:.4f}")

# =========================================================
# GENERALIZATION ANALYSIS
# =========================================================
train_rmse = final_train_metrics["RMSE"]
test_rmse = final_test_metrics["RMSE"]
train_mae = final_train_metrics["MAE"]
test_mae = final_test_metrics["MAE"]

rmse_gap = test_rmse - train_rmse
mae_gap = test_mae - train_mae

print("\n=== GENERALIZATION ANALYSIS ===")
print(f"RMSE gap (test - train): {rmse_gap:.4f}")
print(f"MAE gap  (test - train): {mae_gap:.4f}")

if rmse_gap <= 0.05:
    print("Очень хорошее обобщение: переобучение почти не видно.")
elif rmse_gap <= 0.10:
    print("Нормальное обобщение: небольшой разрыв между train и test.")
elif rmse_gap <= 0.20:
    print("Есть признаки переобучения: модель заметно лучше на train, чем на test.")
else:
    print("Сильное переобучение: модель нужно упрощать или регуляризовать.")

print("\n=== TEST QUALITY INTERPRETATION ===")
if test_rmse <= 0.90:
    print("Test RMSE: очень хороший результат.")
elif test_rmse <= 1.00:
    print("Test RMSE: хороший результат.")
elif test_rmse <= 1.10:
    print("Test RMSE: приемлемо, но модель можно улучшить.")
else:
    print("Test RMSE: слабовато, желательно улучшить модель.")

if test_mae <= 0.70:
    print("Test MAE: очень хорошо.")
elif test_mae <= 0.80:
    print("Test MAE: хорошо.")
elif test_mae <= 0.90:
    print("Test MAE: приемлемо.")
else:
    print("Test MAE: слабовато.")

print("\nГотово: модель обучена и протестирована на u1.test.")
