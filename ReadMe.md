# Analyse de sentiments : prototype Air Paradis

Ce projet compare plusieurs approches de classification de tweets en anglais, puis expose une prédiction par API. L'objectif métier est d'aider Air Paradis à repérer les messages négatifs susceptibles de nécessiter une réponse rapide. Le prototype classe le sentiment d'un tweet ; il ne prédit pas, à lui seul, si un bad buzz aura lieu.

Le travail couvre l'exploration des données, l'entraînement et le suivi MLflow, une API FastAPI, son déploiement sur Azure App Service et le suivi des avis utilisateurs avec Application Insights.

## Vue d'ensemble

```text
Sentiment140 → préparation / train-validation-test → benchmark sur Kaggle ou en local
                                                            ↓
                                      MLflow local ou Databricks : runs et modèles
                                                            ↓
Utilisateur → API FastAPI → sentiment + score ; feedback → SQLite
                                                └─ avis incorrect → Application Insights → alerte
GitHub Actions → tests API → déploiement Azure App Service
```

Quatre familles sont comparées :

| Famille | Représentation et classifieur | Rôle |
| --- | --- | --- |
| TF-IDF + régression logistique | Mots et expressions pondérés, classifieur linéaire | Référence classique et mode API `light` |
| GloVe + LSTM | Vecteurs GloVe Twitter préentraînés, réseau récurrent | Modèle neuronal avancé |
| Word2Vec + GRU | Vecteurs appris sur les seuls tweets d'entraînement, réseau récurrent | Deuxième approche par embeddings |
| DistilBERT + tête dense | Encodeur préentraîné gelé et tête entraînable | Comparaison Transformer et mode API `advanced` |

L'API déployée utilise la version `light`. Le code permet aussi de charger la version `advanced`, mais son déploiement et sa démonstration sur Azure restent à valider. Les modèles et données ne sont pas inclus dans le dépôt.

## Données et protocole

Le corpus [Sentiment140](http://help.sentiment140.com/home) contient 1,6 million de tweets dont les labels ont été obtenus par supervision distante. Le benchmark lit le CSV d'entraînement en `cp1252`, remappe `0` en négatif et `4` en positif, puis prélève 125 000 tweets équilibrés. Pour la provenance et le téléchargement, voir [data/README.md](data/README.md).

Le même découpage stratifié est utilisé pour les quatre familles : **75 000** tweets pour l'entraînement, **25 000** pour la validation et **25 000** pour le test. La graine par défaut est `PROJECT_SEED=42`. Le texte est préparé selon des profils configurables adaptés à chaque modèle.

Pour chaque famille : baseline, recherche Optuna, sélection sur validation, nouvel entraînement de la configuration retenue, réglage du seuil sur validation, puis évaluation sur le jeu de test. La sélection exige une accuracy de validation d'au moins 60 %, puis privilégie le F3 de la classe négative. Les départages utilisent le nombre de tweets négatifs manqués et l'accuracy. Le F3 accorde plus de poids au rappel qu'à la précision.

### Résultats observés

Les mesures suivantes proviennent des runs parents enregistrés dans l'expérience MLflow `sentiment140-benchmark-v1`. Elles concernent le même jeu de test de 25 000 tweets et les seuils choisis sur validation :

| Modèle | F3 négatif | Rappel négatif | Précision négative | Tweets négatifs manqués / 1 000 | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + régression logistique | 0,922 | 98,1 % | 60,0 % | 19,3 | 66,4 % |
| GloVe + LSTM | 0,921 | 98,7 % | 57,6 % | 13,4 | 63,1 % |
| Word2Vec + GRU | 0,922 | 98,2 % | 59,5 % | 18,2 | 65,7 % |
| DistilBERT gelé + tête dense | 0,923 | 99,1 % | 57,2 % | 9,0 | 62,5 % |

DistilBERT manque moins de tweets négatifs sur ce test, mais sa précision négative plus faible entraîne davantage de tweets positifs à examiner. Ces résultats portent sur des tweets historiques étiquetés automatiquement, pas sur des données clients Air Paradis. Les seeds facilitent la reproduction sans garantir une identité numérique parfaite entre matériels et versions de bibliothèques.

## Organisation du dépôt

```text
notebooks/
  eda.ipynb                 Exploration et analyse des données
  modelisation.ipynb        Préparation, protocole et quatre benchmarks
api/
  app/                      API, chargement des modèles, SQLite et télémétrie
  tests/                    Tests automatisés de l'API
  README.md                 Configuration et exploitation détaillées de l'API
tracking/                   Documentation et outils de tracking / reproductibilité
docs/article_benchmark.md   Article de blog illustré sur le benchmark et le MLOps
data/README.md              Source et installation des données Sentiment140
scripts/                    Synchronisation et suivi des notebooks Kaggle
.github/workflows/           Tests et déploiement de l'API
.env.example                Paramètres d'environnement sans secrets
requirements-*.txt          Dépendances selon l'environnement
```

## Démarrage local et tracking MLflow

Prérequis : Python 3.12, Git, une connexion Internet pour les dépendances et suffisamment de ressources pour les modèles neuronaux. La reproduction complète du benchmark peut demander plusieurs heures et un GPU est recommandé.

Dans PowerShell, à la racine du dépôt :

```powershell
py -3.12 -m venv env
.\env\Scripts\python.exe -m pip install --upgrade pip
.\env\Scripts\python.exe -m pip install -r requirements-local.txt
```

Créer `.env` à partir de `.env.example` s'il n'existe pas déjà, puis conserver `MLFLOW_TRACKING_MODE=local` pour un suivi sans compte Databricks. `PROJECT_SEED=42` est la valeur par défaut. Les runs et artefacts sont créés dans `mlruns/`, ignoré par Git.

Vérifier le tracking local avant le benchmark :

```powershell
.\env\Scripts\python.exe tracking\smoke_test.py
.\env\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

Ouvrir l'adresse affichée par MLflow, généralement `http://127.0.0.1:5000`. Le smoke test crée un run de contrôle, pas un modèle entraîné. Le suivi local, les paramètres distants et le smoke test Kaggle sont décrits dans [tracking/02_socle_de_tracking.md](tracking/02_socle_de_tracking.md).

### Lancer les notebooks

1. Télécharger le CSV Sentiment140 dans `data/sentiment140/` en suivant [data/README.md](data/README.md).
2. Installer Jupyter dans l'environnement si nécessaire : `.\env\Scripts\python.exe -m pip install jupyterlab ipykernel`.
3. Depuis la racine du dépôt, définir des chemins absolus pour les runs et le fichier GloVe, puis lancer Jupyter :

   ```powershell
   $env:MLFLOW_LOCAL_DIR = Join-Path (Get-Location) 'mlruns'
   $env:GLOVE_EMBEDDING_PATH = Join-Path (Get-Location) 'data\glove.twitter.27B.50d.txt'
   .\env\Scripts\python.exe -m jupyter lab
   ```

   Adapter le second chemin si le fichier GloVe se trouve ailleurs. Ces variables sont héritées par le noyau Jupyter et restent valables même si son répertoire de travail est `notebooks/`.
4. Sélectionner le noyau de l'environnement et ouvrir `notebooks/modelisation.ipynb`. DistilBERT télécharge `distilbert-base-uncased` depuis Hugging Face lors de la première utilisation.
5. Exécuter les cellules dans l'ordre. TF-IDF est exécuté directement ; les autres familles sont contrôlées par les variables `RUN_GLOVE_LSTM_BENCHMARK`, `RUN_WORD2VEC_GRU_BENCHMARK` et `RUN_DISTILBERT_FROZEN_CLASSIFIER_BENCHMARK`. Elles sont activées dans la configuration actuelle : les passer à `False` pour ignorer temporairement une famille.

L'analyse exploratoire se trouve dans `notebooks/eda.ipynb`. Voir les documents `tracking/04_*` à `tracking/08_*` pour les spécificités et les artefacts de chaque famille.

### Exécuter sur Kaggle avec Databricks

Le notebook de modélisation embarque ses utilitaires pour fonctionner après publication sur Kaggle. Il faut activer Internet, attacher Sentiment140 et le dataset contenant `glove.twitter.27B.50d.txt`, et autoriser pour le notebook les secrets Kaggle `DATABRICKS_HOST`, `DATABRICKS_TOKEN` et `MLFLOW_EXPERIMENT_ID`. Le fichier `.env` local n'est pas transmis au notebook distant.

Le script `scripts/sync_modelisation_to_kaggle.ps1` publie le notebook à partir de `kaggle/modelisation/kernel-metadata.json`. Ce fichier, propre au compte et ignoré par Git, doit d'abord être créé avec les identifiants du notebook et des datasets ; le CLI Kaggle doit être configuré. Exemple depuis la racine :

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\sync_modelisation_to_kaggle.ps1
```

Voir [tracking/02_socle_de_tracking.md](tracking/02_socle_de_tracking.md) et [tracking/05_glove_lstm_benchmark.md](tracking/05_glove_lstm_benchmark.md) pour les prérequis, secrets et chemins. Ne jamais placer un jeton dans le notebook ou dans un fichier versionné.

## API de prédiction

Au démarrage, l'API récupère un run parent MLflow terminé, ses artefacts et son seuil. Définir dans `.env` les paramètres nécessaires : `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_ID` et, pour Databricks, `DATABRICKS_HOST` et `DATABRICKS_TOKEN`. Fixer `LIGHT_MODEL_RUN_ID` ou `ADVANCED_MODEL_RUN_ID` permet de sélectionner précisément un run ; sinon le dernier run parent terminé du nom configuré est choisi. Le run doit contenir les artefacts requis par [api/README.md](api/README.md).

Pour un modèle entraîné localement, renseigner l'ID de l'expérience et l'URI SQLite utilisés par le notebook, par exemple `MLFLOW_TRACKING_URI=sqlite:///mlruns/mlflow.db` depuis la racine. Le smoke test de tracking ne remplace pas l'entraînement nécessaire pour créer le modèle.

```powershell
.\env\Scripts\python.exe -m pip install -r requirements-api.txt
$env:API_MODEL_MODE = 'light'
.\env\Scripts\python.exe -m uvicorn app.main:app --app-dir api --reload
```

Ouvrir `http://127.0.0.1:8000/docs` : `GET /health` indique la version chargée ; `POST /predict` reçoit `{"tweet": "This flight was delayed."}` ; `POST /feedback` enregistre un avis lié au `prediction_id`. Le paramètre `API_MODEL_MODE=advanced` charge DistilBERT et nécessite Torch, Transformers et ses artefacts. La base SQLite est créée au démarrage si nécessaire.

Pour vérifier l'API sans téléchargement de modèle ni accès à Databricks :

```powershell
.\env\Scripts\python.exe -m pytest api/tests
```

## Déploiement, CI/CD et supervision

L'API est prévue pour Azure App Service. `requirements.txt` installe les dépendances de production des modes `light` et `advanced`, avec PyTorch et Transformers. `requirements-api.txt` ajoute les outils de test locaux. Le workflow [api-ci-cd.yml](.github/workflows/api-ci-cd.yml) teste les pull requests et les push sur `main`. Après succès, un push sur `main` ou un déclenchement manuel depuis `main` peut déployer l'API avec une identité Azure fédérée OIDC. Le contrôle après déploiement lit le mode et les IDs de run configurés dans la Web App, puis vérifie la réponse de `/health`. La configuration des variables et de l'identité est détaillée dans [api/README.md](api/README.md).

Si `APPLICATIONINSIGHTS_CONNECTION_STRING` est configurée, chaque feedback avec `is_incorrect=true` émet une trace `incorrect_prediction`, y compris plusieurs feedbacks sur une même prédiction. Une règle Azure Monitor peut compter ces traces et alerter à partir de trois signalements en cinq minutes. Les données transmises incluent le tweet et la prédiction ; l'export est asynchrone et n'est pas une garantie de livraison. Un signalement utilisateur n'est pas une vérité terrain certifiée.

## Préparation de la remise

Le dépôt contient les notebooks, l'API, les tests et un [article de blog sur le benchmark](docs/article_benchmark.md). La présentation de soutenance et ses preuves doivent accompagner la remise. Avant celle-ci, vérifier notamment l'API du modèle avancé sur le cloud, préparer une interface de test **locale** distincte de l'API et documenter les preuves GitHub Actions et Application Insights. La liste détaillée est disponible dans [docs/livrables.md](docs/livrables.md). Les ressources Azure ont un coût potentiel : vérifier le plan et les ressources actives après la démonstration.
