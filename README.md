# FlyOnTime

Projet de fin de formation — prévision du retard (en minutes) des vols
commerciaux au départ et à l'arrivée des 5 plus grands aéroports français,
jusqu'à 72h à l'avance.

## Architecture

```
data → training/ (entraîne le modèle) → model/
                                            │
                     api/ (FastAPI) ───────┘  ← charge modèle + cache une fois au démarrage
                        │  sert /predict, /health, /predictions/recent
                        │
                dashboard/ (Streamlit) → appelle l'API, aucune logique ML/DB

refresh_cache.py (cron quotidien, dans api/) : recalcule les agrégats
d'historique (compagnie, aéroport, météo climatologique) et les pousse sur
S3 — l'API les retélécharge à chaque redémarrage.
```

## Structure du repo

| Dossier | Contenu |
|---|---|
| `api/` | Service FastAPI de prédiction, déployé en continu |
| `dashboard/` | App Streamlit consommant l'API |
| `training/` | Script d'entraînement du modèle (exécution ponctuelle, pas déployé) |
| `model/` | Modèle XGBoost entraîné (format MLflow) |
| `cache/` | Tables de référence pré-calculées (historique, climatologie météo) |
| `data/` | Jeux de données bruts (mouvements, météo, retards agrégés — 179 jours) |
| `legacy/` | Anciens fichiers remplacés au cours du projet, conservés pour traçabilité |
| `scripts/` | Utilitaires de dev (vérif S3, debug colonnes) |

## Démarrage local

**API :**
```bash
cd api
pip install -r requirements-api.txt
uvicorn api:app --reload
```

**Dashboard** (dans un autre terminal, l'API doit tourner) :
```bash
cd dashboard
pip install -r requirements-dashboard.txt
export FLYONTIME_API_URL=http://localhost:8000
streamlit run dashboard.py
```

**Réentraîner le modèle :**
```bash
cd training
pip install -r requirements-training.txt
python train.py
```

**Rafraîchir le cache manuellement :**
```bash
cd api
python refresh_cache.py
```

## Déploiement (Render)

`render.yaml` à la racine déclare les 3 composants (API, dashboard, cron)
en un Blueprint. Sur [render.com](https://dashboard.render.com/blueprints),
connecter ce repo et renseigner les secrets (`AWS_ACCESS_KEY_ID`,
`AWS_SECRET_ACCESS_KEY`, `DATABASE_URL`) dans l'interface — jamais commités.

⚠️ Avant le premier déploiement de l'API, `refresh_cache.py` doit avoir été
exécuté au moins une fois (en local ou via le cron) pour que le cache
existe côté S3.

## Points d'architecture à retenir

- **Pas de fuite de données** : seules les features connues à J-72h sont
  utilisées (aucune donnée post-décollage/atterrissage). Voir les
  commentaires dans `feature_engineering.py`.
- **Split temporel** (pas aléatoire) pour l'évaluation, avec un gap de
  sécurité de 3 jours entre train et test — voir `training/train.py`.
- **Cache partagé via S3, pas via disque local** : sur Render, le cron job
  et l'API tournent dans des conteneurs séparés sans stockage partagé.
- `feature_engineering.py` est dupliqué entre `api/` et `training/` (deux
  contextes d'exécution/déploiement distincts) — à garder synchronisé
  manuellement, ou à migrer vers un package partagé si le projet grandit.
