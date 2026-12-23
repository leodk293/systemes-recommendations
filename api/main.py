"""Lancer : uvicorn api.main:app --reload"""
import json
import sys
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from program import explain, weekly_program  
from recommenders import DATA, Recommender, load  

exercises, users, inter = load()
alpha_file = DATA / "alpha.json"
alpha = json.loads(alpha_file.read_text())["alpha"] if alpha_file.exists() else 0.5
reco = Recommender(exercises, inter, alpha)
profiles = {u["user_id"]: u for u in users.to_dict("records")}

app = FastAPI(title="Recommandation sportive")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000"],
                   allow_methods=["*"], allow_headers=["*"])


class Profile(BaseModel):
    age: int = Field(ge=18, le=90)
    niveau: Literal[1, 2, 3]
    objectif: Literal["force", "perte_de_poids", "endurance"]
    materiel: Literal["aucun", "halteres", "salle"]
    seances_semaine: Literal[2, 3, 4, 5]
    duree_seance: Literal[30, 45, 60]
    limitations: Literal["aucune", "genou", "dos", "epaule"]


def get_user(user_id):
    if user_id not in profiles:
        raise HTTPException(404, "Utilisateur inconnu")
    return profiles[user_id]


@app.get("/users")
def list_users():
    return list(profiles.values())


@app.get("/recommend/{user_id}")
def recommend(user_id: int, k: int = 10):
    user = get_user(user_id)
    done = [reco.pos[e] for e in inter[inter["user_id"] == user_id]["exercise_id"]]
    return [{"exercise_id": int(reco.ex.loc[i, "exercise_id"]), "nom": reco.ex.loc[i, "nom"],
             "explication": explain(user, reco.ex.loc[i])}
            for i in reco.recommend(user, k=max(1, min(k, 50)), exclude=done)]


@app.get("/program/{user_id}")
def program(user_id: int):
    return weekly_program(reco, get_user(user_id))


@app.post("/program")
def program_new_user(profile: Profile):
    return weekly_program(reco, profile.model_dump())
