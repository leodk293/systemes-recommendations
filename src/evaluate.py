"""Compare les modèles. Usage : python src/evaluate.py"""
import json

import numpy as np
import pandas as pd

from recommenders import DATA, Recommender, allowed_mask, load, split

MODELS = ["popularity", "content", "svd", "hybrid"]


def ranking_metrics(recs, relevant, k):
    gains = np.array([i in relevant for i in recs[:k]], float)
    disc = 1 / np.log2(np.arange(2, k + 2))
    hits = gains.sum()
    return (hits / k, hits / len(relevant),
            (gains * disc[:len(gains)]).sum() / disc[:min(len(relevant), k)].sum())


def evaluate(reco, users, target, seen, model, k=10):
    rows, catalogue = [], set()
    for user in users.to_dict("records"):
        t = target[target["user_id"] == user["user_id"]]
        relevant = {reco.pos[e] for e in t[t["note"] >= 4]["exercise_id"]}
        if not relevant:
            continue
        exclude = [reco.pos[e] for e in seen[seen["user_id"] == user["user_id"]]["exercise_id"]]
        recs = reco.recommend(user, model, k, exclude)
        if not recs:
            continue
        catalogue.update(recs)
        diversity = reco.ex.loc[recs, "muscle"].nunique() / min(len(recs), reco.ex["muscle"].nunique())
        rows.append((*ranking_metrics(recs, relevant, k), diversity))
    p, r, n, d = np.mean(rows, axis=0)
    return {"Precision": p, "Recall": r, "NDCG": n, "Diversite": d,
            "Couverture": len(catalogue) / len(reco.ex)}


def rmse(reco, test):
    err = [reco.pred[reco.users[t.user_id], reco.pos[t.exercise_id]] - t.note for t in test.itertuples()]
    return float(np.sqrt(np.mean(np.square(err))))


if __name__ == "__main__":
    exercises, users, inter = load()
    train, val, test = split(inter)

    # 1. Réglage de alpha sur la validation
    reco = Recommender(exercises, train)
    scores = {}
    for alpha in np.linspace(0, 1, 11):
        reco.alpha = alpha
        scores[alpha] = evaluate(reco, users, val, train, "hybrid")["NDCG"]
    best = float(max(scores, key=scores.get))
    (DATA / "alpha.json").write_text(json.dumps({"alpha": best}))
    print(f"Meilleur alpha : {best:.1f}\n")

    # 2. Comparaison sur le test
    reco.alpha = best
    seen = pd.concat([train, val])
    for k in (5, 10):
        table = pd.DataFrame({m: evaluate(reco, users, test, seen, m, k) for m in MODELS}).T
        table.to_csv(DATA / f"resultats_k{k}.csv")
        print(f"K = {k}\n{table.round(3)}\n")
    print(f"RMSE SVD : {rmse(reco, test):.3f}")
    print(f"RMSE moyenne globale (référence) : {np.sqrt(((test['note'] - train['note'].mean()) ** 2).mean()):.3f}\n")

    # 3. Démarrage à froid : nouveaux utilisateurs
    cold = users.sample(50, random_state=1)
    warm = inter[~inter["user_id"].isin(cold["user_id"])]
    reco_cold = Recommender(exercises, warm, best)
    print("Nouveaux utilisateurs (NDCG@10)")
    for m in ("popularity", "content"):
        print(f"  {m:11s} {evaluate(reco_cold, cold, inter, inter.iloc[0:0], m)['NDCG']:.3f}")

    # 4. Démarrage à froid : nouveaux exercices (jamais notés à l'apprentissage)
    new_ids = exercises.sample(frac=0.15, random_state=2)["exercise_id"]
    is_new = inter["exercise_id"].isin(new_ids)
    reco_item = Recommender(exercises, inter[~is_new], best)
    old = [reco_item.pos[e] for e in exercises["exercise_id"] if e not in set(new_ids)]
    old_rows = pd.DataFrame({"user_id": np.repeat(users["user_id"], len(old)),
                             "exercise_id": np.tile(exercises.loc[old, "exercise_id"], len(users))})
    print("Nouveaux exercices (NDCG@5)")
    for m in ("popularity", "content"):
        print(f"  {m:11s} {evaluate(reco_item, users, inter[is_new], old_rows, m, 5)['NDCG']:.3f}")
