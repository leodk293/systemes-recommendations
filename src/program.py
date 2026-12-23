"""Construit le programme hebdomadaire à partir des recommandations."""

JOURS = {2: ["Lundi", "Jeudi"], 3: ["Lundi", "Mercredi", "Vendredi"],
         4: ["Lundi", "Mardi", "Jeudi", "Vendredi"],
         5: ["Lundi", "Mardi", "Mercredi", "Vendredi", "Samedi"]}


def explain(user, ex):
    reasons = [f"travaille : {ex['muscle']}",
               "sans matériel" if ex["materiel"] == "aucun" else f"matériel : {ex['materiel']}",
               f"niveau {ex['niveau']}/3 (le vôtre : {user['niveau']}/3)",
               f"objectif visé : {user['objectif'].replace('_', ' ')}"]
    if user["limitations"] != "aucune":
        reasons.append(f"non contre-indiqué ({user['limitations']})")
    return ", ".join(reasons)


def weekly_program(reco, user):
    ranked = reco.recommend(user, k=len(reco.ex))
    used, program = set(), []
    for day in JOURS[user["seances_semaine"]]:
        session, muscles, total = [], {}, 0
        # 1er passage : un exercice par muscle ; 2e passage : deux au maximum
        for limit in (1, 2):
            for i in ranked:
                ex = reco.ex.loc[i]
                if i in used or muscles.get(ex["muscle"], 0) >= limit:
                    continue
                if total + ex["duree_min"] > user["duree_seance"]:
                    continue
                used.add(i)
                muscles[ex["muscle"]] = muscles.get(ex["muscle"], 0) + 1
                total += int(ex["duree_min"])
                session.append({"exercise_id": int(ex["exercise_id"]), "nom": ex["nom"],
                                "duree_min": int(ex["duree_min"]), "explication": explain(user, ex)})
        program.append({"jour": day, "duree_totale": total, "exercices": session})
    return program
