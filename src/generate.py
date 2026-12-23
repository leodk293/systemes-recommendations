"""Génère data/exercises.csv, data/users.csv et data/interactions.csv.

Usage (depuis la racine du projet) : python src/generate.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

MUSCLES = ["pectoraux", "dos", "jambes", "epaules", "bras", "abdos", "cardio"]
MATERIELS = ["aucun", "halteres", "salle"]  # du moins au plus équipé
OBJECTIFS = ["force", "perte_de_poids", "endurance"]
LIMITATIONS = ["aucune", "genou", "dos", "epaule"]


def make_exercises(n=200):
    rows = []
    for i in range(1, n + 1):
        muscle = str(rng.choice(MUSCLES))
        kind = "cardio" if muscle == "cardio" else str(rng.choice(["musculation", "circuit"], p=[0.7, 0.3]))
        risks = {"jambes": "genou", "cardio": "genou", "dos": "dos", "epaules": "epaule", "pectoraux": "epaule"}
        contra = risks[muscle] if muscle in risks and rng.random() < 0.4 else "aucune"
        rows.append({
            "exercise_id": i,
            "nom": f"{muscle}_{kind}_{i}",
            "muscle": muscle,
            "type": kind,
            "materiel": str(rng.choice(MATERIELS, p=[0.4, 0.3, 0.3])),
            "niveau": int(rng.integers(1, 4)),      # 1 débutant, 3 avancé
            "intensite": int(rng.integers(1, 6)),   # 1 à 5
            "duree_min": int(rng.choice([5, 8, 10, 15])),
            "contre_indications": contra,
        })
    return pd.DataFrame(rows)


def make_users(n=500):
    return pd.DataFrame({
        "user_id": np.arange(1, n + 1),
        "age": rng.integers(18, 61, n),
        "niveau": rng.choice([1, 2, 3], n, p=[0.5, 0.35, 0.15]),
        "objectif": rng.choice(OBJECTIFS, n),
        "materiel": rng.choice(MATERIELS, n, p=[0.3, 0.3, 0.4]),
        "seances_semaine": rng.integers(2, 6, n),
        "duree_seance": rng.choice([30, 45, 60], n),
        "limitations": rng.choice(LIMITATIONS, n, p=[0.7, 0.1, 0.1, 0.1]),
    })


def allowed(user, ex):
    """Exercices que l'utilisateur peut réellement faire."""
    ok = ex["materiel"].map(MATERIELS.index) <= MATERIELS.index(user.materiel)
    ok &= ex["niveau"] <= user.niveau + 1
    if user.limitations != "aucune":
        ok &= ex["contre_indications"] != user.limitations
    return ex[ok]


def goal_match(objectif, ex):
    if objectif == "force":
        return 1.0 if ex.type == "musculation" else -0.5
    if objectif == "perte_de_poids":
        return 1.0 if ex.type in ("cardio", "circuit") else -0.3
    return 1.0 if ex.type == "cardio" else (0.3 if ex.type == "circuit" else -0.5)


def make_interactions(users, exercises):
    rows = []
    for user in users.itertuples():
        pool = allowed(user, exercises)
        # Goûts cachés : utilisés ici, jamais lus par le recommandeur
        taste = dict(zip(MUSCLES, rng.normal(0, 0.8, len(MUSCLES))))
        weights = np.exp([goal_match(user.objectif, e) + taste[e.muscle] for e in pool.itertuples()])
        n = min(int(rng.integers(20, 41)), len(pool))
        ids = rng.choice(pool.index, size=n, replace=False, p=weights / weights.sum())
        for ex in exercises.loc[ids].itertuples():
            score = (3 + 0.7 * goal_match(user.objectif, ex)
                     - 0.4 * abs(user.niveau - ex.niveau)
                     + taste[ex.muscle] + rng.normal(0, 0.5))
            note = int(np.clip(round(score), 1, 5))
            fait = int(rng.random() < 0.3 + 0.14 * note)
            rows.append((user.user_id, ex.exercise_id, fait, note))
    return pd.DataFrame(rows, columns=["user_id", "exercise_id", "fait", "note"])


if __name__ == "__main__":
    out = Path("data")
    out.mkdir(exist_ok=True)
    exercises, users = make_exercises(), make_users()
    interactions = make_interactions(users, exercises)
    for name, df in [("exercises", exercises), ("users", users), ("interactions", interactions)]:
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"{name}.csv : {len(df)} lignes")
    print(f"Sparsité : {1 - len(interactions) / (len(users) * len(exercises)):.1%}")
