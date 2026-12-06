# API de prédiction locale

L'API charge un artifact `selected_model` depuis le run parent MLflow du benchmark. Le mode est choisi au démarrage, jamais à la requête : `light` charge TF-IDF + Logistic Regression et `advanced` charge DistilBERT.

## Configuration

Copier les paramètres API de `.env.example` dans `.env`, puis renseigner les secrets Databricks déjà utilisés pour le tracking. Le nom du run parent est utilisé par défaut ; l'API choisit le dernier run parent terminé portant ce nom. Pour figer précisément une release, définir `LIGHT_MODEL_RUN_ID` ou `ADVANCED_MODEL_RUN_ID`.

## Lancement local

```powershell
py -m venv env
.\env\Scripts\Activate.ps1
pip install -r requirements-api.txt
$env:API_MODEL_MODE = 'light'
uvicorn app.main:app --app-dir api --reload
```

L'API initialise automatiquement `api/data/sentiment_api.sqlite3`. Consulter `http://127.0.0.1:8000/docs`, puis appeler `POST /predict`. La réponse contient un `prediction_id` à fournir à `POST /feedback` si un utilisateur estime la prédiction incorrecte.

## Tests sans modèle distant

```powershell
pytest api/tests
```

Les tests injectent un modèle factice : ils vérifient les handlers FastAPI et SQLite sans identifiants Databricks, ni téléchargement de poids. Le smoke test HTTP réel sera exécuté après le premier lancement Uvicorn hors environnement de test isolé.

## Déploiement Azure des modes light et advanced

Le `requirements.txt` à la racine regroupe les dépendances de production des deux modes. Il réutilise `requirements-api-light.txt` et ajoute PyTorch et Transformers. L'index officiel des wheels PyTorch CPU est inclus pour l'inférence sur App Service. `requirements-api.txt` reprend ce même environnement et ajoute les outils de test locaux.

Après le déploiement de ces dépendances, le choix du modèle se fait dans les variables d'environnement de la Web App. Définir `API_MODEL_MODE=light` pour TF-IDF + régression logistique ou `API_MODEL_MODE=advanced` pour DistilBERT. `LIGHT_MODEL_RUN_ID` et `ADVANCED_MODEL_RUN_ID` permettent de figer le run de chaque mode. En l'absence d'ID, l'API utilise le dernier run parent terminé du nom correspondant.

Enregistrer le changement de paramètres et redémarrer l'application pour charger le modèle choisi. Vérifier que `GET /health` renvoie le `model_mode` et le `model_run_id` attendus, puis tester `POST /predict`. Le chargement de DistilBERT requiert ses artefacts MLflow et des ressources mémoire adaptées. Son fonctionnement réel sur Azure reste à valider lors de cette bascule.

## Artifacts attendus

Le mode `light` charge le pipeline `selected_model`. Le mode `advanced` utilise en priorité `transformer_checkpoint.pt`, avec `transformer_model_config.json` et `inference_contract.json`, pour reconstruire le modèle. Les anciens runs qui ont sauvegardé le modèle PyTorch complet sous `selected_model` restent pris en charge lorsque le checkpoint séparé est absent. `MODEL_ARTIFACT_PATH` permet de personnaliser ce chemin. Le chargement des deux formats s'effectue sur CPU.

Les deux modes utilisent `decision_threshold.json`. Le mode `advanced` requiert aussi `transformer_tokenizer/`, `preprocessing_config.json` et `sequence_config.json` pour reproduire la préparation et l'inférence du benchmark. Le modèle PyTorch complet d'un ancien run est désérialisé avec son module pickle MLflow. Utiliser les artefacts du benchmark de ce projet, provenant du workspace de confiance.

## Traces des prédictions signalées

Lorsque `APPLICATIONINSIGHTS_CONNECTION_STRING` est définie, l'API initialise Microsoft OpenTelemetry au démarrage. Après enregistrement d'un feedback avec `is_incorrect=true`, une trace `incorrect_prediction` est envoyée à Application Insights avec `prediction_id`, `feedback_id`, `tweet`, `predicted_sentiment`, `model_mode`, `model_run_id` et, s'il est fourni, `user_expected_sentiment`. Les feedbacks corrects et les identifiants inconnus ne génèrent pas cette trace. Sans chaîne de connexion, la télémétrie reste désactivée et l'API fonctionne localement.

L'export est asynchrone et sans garantie de livraison : une erreur d'initialisation ou d'émission ne remet pas en cause le feedback déjà enregistré dans SQLite. Le compte des traces peut donc différer des feedbacks stockés. La trace contient le texte du tweet : limiter l'accès et adapter la conservation aux données utilisées. Éviter les mécanismes d'échantillonnage qui pourraient éliminer les traces utilisées par l'alerte, et vérifier ce comportement dans l'environnement réel.

Après déploiement, créer une prédiction puis soumettre un feedback incorrect ; dans Application Insights > Journaux, rechercher :

```kusto
traces
| where timestamp > ago(1h)
| where message == 'incorrect_prediction'
| project timestamp, customDimensions
| order by timestamp desc
```

Dans l'espace Log Analytics, les noms équivalents sont `AppTraces`, `TimeGenerated`, `Message` et `Properties`. Les traces peuvent mettre plusieurs minutes à apparaître. Une règle d'alerte doit être configurée séparément après validation de la collecte, du choix de comptage et du destinataire.

## CI/CD GitHub Actions vers Azure

Le workflow `.github/workflows/api-ci-cd.yml` teste l'API sur les pull requests vers `main`, les push sur `main` et les lancements manuels. Il installe les dépendances de production des deux modes et vérifie les imports nécessaires à DistilBERT. Après réussite des tests, les push sur `main` et les lancements manuels depuis `main` déploient l'API sur `oc-project-7`.

Les déploiements sont sérialisés et vérifient `/health` pendant 10 minutes au maximum. Pour ce contrôle, le workflow lit les paramètres `API_MODEL_MODE`, `LIGHT_MODEL_RUN_ID` et `ADVANCED_MODEL_RUN_ID` de la Web App. Il exige le mode configuré dans Azure, avec `light` comme valeur par défaut, ainsi que l'ID du run sélectionné lorsqu'il est renseigné. Chaque lecture Azure se limite à ces trois paramètres.

Les variables GitHub Actions facultatives `LIGHT_MODEL_RUN_ID` et `ADVANCED_MODEL_RUN_ID` servent de valeurs de repli lorsque l'ID correspondant est absent des paramètres Azure. Si aucun ID attendu n'est fourni, le contrôle exige un run identifié dans le mode choisi. Une configuration Azure avec un ID de run a priorité sur la variable GitHub correspondante. Un échec du contrôle fait échouer le job de déploiement.

Le workflow empaquette uniquement `api/app`, `requirements.txt` et `requirements-api-light.txt` ; il ne déploie ni `.env` ni la base SQLite locale. L'App Service doit conserver `SCM_DO_BUILD_DURING_DEPLOYMENT=true`, sa commande de démarrage et ses variables Databricks. Le `DATABRICKS_TOKEN` reste dans Azure et n'est pas nécessaire à GitHub Actions.

Pour autoriser GitHub à déployer, configurer une identité Azure fédérée OIDC avec :

- issuer : `https://token.actions.githubusercontent.com` ;
- subject : `repo:MouhamedDiagne/projet_7:ref:refs/heads/main` ;
- audience : `api://AzureADTokenExchange` ;
- rôle `Website Contributor` limité à la Web App `oc-project-7`.

Dans GitHub, sous **Settings → Secrets and variables → Actions**, créer les secrets `AZURE_CLIENT_ID`, `AZURE_TENANT_ID` et `AZURE_SUBSCRIPTION_ID` avec les identifiants de cette identité et de la souscription. Les variables de run facultatives décrites ci-dessus permettent aussi de vérifier une release que l'API sélectionne par nom. Ces identifiants OIDC sont distincts du token Databricks.

Le workflow doit être commité et poussé pour s'exécuter. Après le premier déploiement, vérifier les logs GitHub Actions, puis appeler `/predict` et `/feedback` manuellement : les tests isolés et `/health` ne valident pas à eux seuls une prédiction réelle.
