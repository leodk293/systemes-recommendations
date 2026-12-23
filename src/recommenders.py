"""Chargement des données, règles et modèles de recommandation."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds

DATA = Path(__file__).resolve().parents[1] / "data"
MATERIELS = ["aucun", "halteres", "salle"]
# Connaissance métier utilisée par le modèle de contenu (objectif -> type d'exercice)
AFFINITE = {
    "force": {"musculation": 1.0},
    "perte_de_poids": {"cardio": 1.0, "circuit": 1.0},
    "endurance": {"cardio": 1.0, "circuit": 0.5},
}


def load():
    return tuple(pd.read_csv(DATA / f"{n}.csv") for n in ("exercises", "users", "interactions"))


def split(inter, seed=0):
    """Découpage 70 / 10 / 20 pour chaque utilisateur."""
    shuffled = inter.sample(frac=1, random_state=seed)
    rank = shuffled.groupby("user_id").cumcount() / shuffled.groupby("user_id")["note"].transform("size")
    return shuffled[rank < 0.7], shuffled[(rank >= 0.7) & (rank < 0.8)], shuffled[rank >= 0.8]


def allowed_mask(user, ex):
    """Règles d'exclusion : matériel, difficulté, contre-indications."""
    ok = ex["materiel"].map(MATERIELS.index) <= MATERIELS.index(user["materiel"])
    ok &= ex["niveau"] <= user["niveau"] + 1
    if user["limitations"] != "aucune":
        ok &= ex["contre_indications"] != user["limitations"]
    return ok.to_numpy(copy=True)


def scale(x):
    spread = x.max() - x.min()
    return (x - x.min()) / spread if spread > 0 else np.zeros_like(x)


class Recommender:
    """Tous les scores sont des tableaux alignés sur les lignes de `exercises`."""

    def __init__(self, exercises, train, alpha=0.5, k=8):
        self.ex = exercises.reset_index(drop=True)
        self.alpha = alpha
        self.pos = {e: i for i, e in enumerate(self.ex["exercise_id"])}
        X = pd.get_dummies(self.ex[["muscle", "type"]]).to_numpy(float)
        self.X = X / np.linalg.norm(X, axis=1, keepdims=True)

        self.history = {
            u: (g["exercise_id"].map(self.pos).to_numpy(), g["note"].to_numpy(float))
            for u, g in train.groupby("user_id")
        }
        self.popular = np.zeros(len(self.ex))
        for e, n in train[train["note"] >= 4]["exercise_id"].value_counts().items():
            self.popular[self.pos[e]] = n
        self._fit_svd(train, k)

    def _fit_svd(self, train, k):
        users = {u: i for i, u in enumerate(train["user_id"].unique())}
        r = train["user_id"].map(users).to_numpy()
        c = train["exercise_id"].map(self.pos).to_numpy()
        v = train["note"].to_numpy(float)
        self.mu = v.mean()
        n_i = np.bincount(c, minlength=len(self.ex))
        b_i = np.bincount(c, v - self.mu, len(self.ex)) / (n_i + 5)
        n_u = np.bincount(r, minlength=len(users))
        b_u = np.bincount(r, v - self.mu - b_i[c], len(users)) / (n_u + 5)
        M = np.zeros((len(users), len(self.ex)))
        M[r, c] = v - self.mu - b_u[r] - b_i[c]
        U, s, Vt = svds(M, k=k, v0=np.ones(min(M.shape)))
        self.pred = self.mu + b_u[:, None] + b_i[None, :] + (U * s) @ Vt
        self.users, self.b_i = users, b_i

    # --- Modèles -----------------------------------------------------------
    def popularity(self, user):
        return self.popular

    def content(self, user):
        goal = self.ex["type"].map(AFFINITE[user["objectif"]]).fillna(0).to_numpy()
        level = 1 - np.abs(self.ex["niveau"].to_numpy() - user["niveau"]) / 2
        score = goal + 0.5 * level
        hist = self.history.get(user.get("user_id"))
        if hist:  # goûts déduits de l'historique
            idx, notes = hist
            taste = (notes - notes.mean()) @ self.X[idx]
            norm = np.linalg.norm(taste)
            if norm > 0:
                score = score + 1.5 * (self.X @ taste) / norm
        return score

    def svd(self, user):
        row = self.users.get(user.get("user_id"))
        return self.pred[row] if row is not None else self.mu + self.b_i

    def hybrid(self, user):
        if user.get("user_id") not in self.users:  # démarrage à froid
            return self.content(user)
        return self.alpha * scale(self.content(user)) + (1 - self.alpha) * scale(self.svd(user))

    def recommend(self, user, model="hybrid", k=10, exclude=()):
        mask = allowed_mask(user, self.ex)
        mask[list(exclude)] = False
        scores = np.where(mask, getattr(self, model)(user), -np.inf)
        order = np.argsort(-scores, kind="stable")
        return [i for i in order[:k] if mask[i]]
