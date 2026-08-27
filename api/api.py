"""
FlyOnTime — API de prédiction du retard (en minutes) des vols commerciaux,
au départ et à l'arrivée, à horizon 72h.

Le modèle et les tables de référence (cache rafraîchi 1x/jour par
refresh_cache.py) sont chargés une fois au démarrage, pas à chaque requête.

Documentation interactive : /docs (Swagger UI) ou /redoc.
"""

from datetime import datetime
from typing import Optional

import mlflow.pyfunc
import pandas as pd
from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from engine import save_prediction_log, fetch_recent_logs
from feature_engineering import build_features_for_single_flight, load_reference_tables, COVERED_AIRPORTS
from refresh_cache import refresh as refresh_cache

MODEL_PATH = "model"
CACHE_DIR = "cache"

app = FastAPI(
    title="FlyOnTime API",
    description=(
        "Prédit, en minutes, le retard d'un vol commercial au départ ou à "
        "l'arrivée d'un des 5 plus grands aéroports français, jusqu'à 72h "
        "à l'avance. Le modèle (XGBoost) et les agrégats d'historique sont "
        "chargés une fois au démarrage ; le cache d'agrégats est ensuite "
        "rafraîchi automatiquement une fois par jour par une tâche planifiée "
        "intégrée à l'API (voir refresh_cache.py)."
    ),
    version="1.0.0",
    contact={"name": "FlyOnTime — projet de fin de formation"},
)

_state = {"model": None, "ref": None}
_scheduler = BackgroundScheduler()


def _scheduled_refresh():
    """Appelée une fois par jour par le scheduler. Ne bloque jamais l'API :
    en cas d'échec (S3 indisponible, etc.), on garde le cache précédent."""
    try:
        new_ref = refresh_cache(push_to_s3=False)
        _state["ref"] = new_ref
        print(f"[scheduler] Cache rafraîchi automatiquement ({new_ref['refreshed_at']})")
    except Exception as e:
        print(f"[warn] Rafraîchissement planifié échoué, cache précédent conservé : {e}")


@app.on_event("startup")
def load_resources():
    _state["model"] = mlflow.pyfunc.load_model(MODEL_PATH)
    _state["ref"] = load_reference_tables(CACHE_DIR)
    print(f"[startup] Modèle et cache chargés (cache du {_state['ref']['refreshed_at']})")

    # Rafraîchissement quotidien intégré — remplace le Cron Job séparé
    # utilisé sur Render ; ici l'API et le job tournent dans le même
    # conteneur (Hugging Face Spaces n'a pas de Cron Job natif).
    _scheduler.add_job(_scheduled_refresh, "interval", hours=24, id="daily_cache_refresh")
    _scheduler.start()


@app.on_event("shutdown")
def stop_scheduler():
    _scheduler.shutdown(wait=False)


class PredictionRequest(BaseModel):
    icao: str = Field(
        ...,
        description=f"Code OACI de l'aéroport. Aéroports couverts : {', '.join(COVERED_AIRPORTS)}.",
        examples=["LFPG"],
    )
    flight_type: str = Field(
        ...,
        description="Type de mouvement : 'departure' (départ) ou 'arrival' (arrivée).",
        examples=["departure"],
    )
    scheduled_utc: datetime = Field(
        ...,
        description="Horaire théorique du vol, en UTC, format ISO 8601. "
                    "Peut être jusqu'à 72h dans le futur.",
        examples=["2026-04-01T08:30:00Z"],
    )
    airline: str = Field(
        ...,
        description="Nom de la compagnie aérienne. Si inconnue du modèle, "
                    "une valeur médiane est utilisée en repli.",
        examples=["Air France"],
    )
    destination_icao: Optional[str] = Field(
        None,
        description="Code OACI de l'aéroport de destination (pertinent pour les "
                    "départs). Optionnel — une valeur médiane est utilisée si absent.",
        examples=["LFML"],
    )

    class Config:
        json_schema_extra = {
            "example": {
                "icao": "LFPG",
                "flight_type": "departure",
                "scheduled_utc": "2026-04-01T08:30:00Z",
                "airline": "Air France",
                "destination_icao": "LFML",
            }
        }


class PredictionResponse(BaseModel):
    predicted_delay_minutes: float = Field(..., description="Retard prédit, en minutes (peut être négatif = avance).")
    icao: str
    flight_type: str
    scheduled_utc: datetime
    cache_refreshed_at: str = Field(..., description="Date de dernier rafraîchissement du cache d'agrégats utilisé.")

    class Config:
        json_schema_extra = {
            "example": {
                "predicted_delay_minutes": 21.8,
                "icao": "LFPG",
                "flight_type": "departure",
                "scheduled_utc": "2026-04-01T08:30:00Z",
                "cache_refreshed_at": "2026-08-27T08:38:05.338521+00:00",
            }
        }


class HealthResponse(BaseModel):
    status: str = Field(..., description="'ok' si le modèle et le cache sont chargés, sinon 'not_ready'.")
    cache_refreshed_at: Optional[str] = None


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["monitoring"],
    summary="Vérifie que l'API est prête à servir des prédictions",
)
def health():
    return {
        "status": "ok" if _state["model"] is not None else "not_ready",
        "cache_refreshed_at": _state["ref"]["refreshed_at"] if _state["ref"] else None,
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["prédiction"],
    summary="Prédit le retard d'un vol",
    responses={
        400: {"description": "Aéroport non couvert par le modèle"},
        422: {"description": "flight_type invalide (doit être 'departure' ou 'arrival')"},
        503: {"description": "Modèle ou cache non chargés (redémarrage en cours)"},
    },
)
def predict(req: PredictionRequest):
    """
    Construit les features du vol à partir des tables de référence mises en
    cache (historique compagnie/aéroport, climatologie météo, trafic
    planifié) et retourne le retard prédit en minutes.

    Chaque prédiction est journalisée dans NeonDB (best-effort : un échec de
    log n'empêche pas la réponse).
    """
    if _state["model"] is None or _state["ref"] is None:
        raise HTTPException(status_code=503, detail="Modèle ou cache non chargés")
    if req.flight_type not in ("departure", "arrival"):
        raise HTTPException(status_code=422, detail="flight_type doit être 'departure' ou 'arrival'")
    if req.icao not in COVERED_AIRPORTS:
        raise HTTPException(
            status_code=400,
            detail=f"Aéroport '{req.icao}' non couvert par le modèle. "
                   f"Aéroports disponibles : {', '.join(COVERED_AIRPORTS)}",
        )

    X = build_features_for_single_flight(
        icao=req.icao,
        scheduled_utc=req.scheduled_utc,
        airline=req.airline,
        destination_icao=req.destination_icao,
        is_departure=(req.flight_type == "departure"),
        ref=_state["ref"],
    )
    predicted = float(_state["model"].predict(X)[0])

    # Log asynchrone-friendly : on ne bloque pas la réponse si NeonDB est lent/down
    try:
        save_prediction_log(req.icao, predicted, f"API predict ({req.flight_type})", "n/a")
    except Exception as e:
        print(f"[warn] Log NeonDB échoué : {e}")

    return PredictionResponse(
        predicted_delay_minutes=round(predicted, 1),
        icao=req.icao,
        flight_type=req.flight_type,
        scheduled_utc=req.scheduled_utc,
        cache_refreshed_at=_state["ref"]["refreshed_at"],
    )


class RecentPredictionLog(BaseModel):
    timestamp: datetime
    icao: str
    predicted_delay_minutes: float
    cause: str


@app.get(
    "/predictions/recent",
    response_model=list[RecentPredictionLog],
    tags=["prédiction"],
    summary="Historique des dernières prédictions journalisées (NeonDB)",
)
def recent_predictions(limit: int = 10):
    """Expose l'historique NeonDB via l'API plutôt que de laisser le
    dashboard se connecter directement à la base — le dashboard n'a ainsi
    aucun secret de base de données à gérer."""
    rows = fetch_recent_logs(limit=limit)
    return [
        RecentPredictionLog(timestamp=r[0], icao=r[1], predicted_delay_minutes=r[2], cause=r[3])
        for r in rows
    ]

