"""Analyse exploratoire. Usage : python src/eda.py"""
import matplotlib.pyplot as plt

from recommenders import DATA, load

exercises, users, inter = load()
print(f"Sparsité : {1 - len(inter) / (len(users) * len(exercises)):.1%}")
print(f"Valeurs manquantes : {sum(d.isna().sum().sum() for d in (exercises, users, inter))}")

fig, ax = plt.subplots(2, 2, figsize=(10, 7))
inter["note"].value_counts().sort_index().plot.bar(ax=ax[0, 0], title="Distribution des notes")
ax[0, 1].plot(inter["exercise_id"].value_counts().to_numpy())
ax[0, 1].set_title("Popularité des exercices (longue traîne)")
inter.groupby("user_id").size().plot.hist(ax=ax[1, 0], title="Interactions par utilisateur")
users["objectif"].value_counts().plot.bar(ax=ax[1, 1], title="Objectifs")
fig.tight_layout()
fig.savefig(DATA / "eda.png", dpi=150)
