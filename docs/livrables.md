# Préparer les livrables de la soutenance

Cette liste reprend les livrables indiqués dans les consignes du projet. Elle distingue ce qui est présent dans le dépôt et les points à finaliser avant la remise.

## État des livrables

1. **API de prédiction sur le cloud.** L'API et sa chaîne de déploiement Azure existent. Le mode `light` a été déployé ; le mode avancé DistilBERT doit encore être chargé, déployé et testé sur la ressource cloud pour répondre au cas avancé demandé. Conserver l'URL de l'API pour la remise et vérifier `/health`, `/predict` et `/feedback`.
2. **Scripts et notebooks de modélisation.** `notebooks/modelisation.ipynb` contient les quatre familles et le suivi MLflow ; `notebooks/eda.ipynb` contient l'exploration. Les corpus et poids ne sont pas inclus ; leur provenance et leur installation sont décrites dans le dépôt. Après restauration des cellules de benchmark, une exécution complète reste à effectuer pour confirmer les résultats dans l'environnement final.
3. **Dossier de code versionné.** Le dépôt réunit les notebooks, l'API, ses tests, les dépendances, la documentation, les outils de suivi et le workflow GitHub Actions. Vérifier les modifications et l'état du dépôt distant avant la remise ; ne pas inclure `.env`, les données brutes, les environnements Python ni les bases locales.
4. **Interface locale de test de l'API.** Une interface exécutée en local, sous forme de notebook ou d'application Streamlit, est demandée : saisir un tweet, afficher la prédiction, recueillir sa validation et envoyer le feedback incorrect. L'interface de documentation `/docs` de FastAPI facilite les essais, mais il reste à fournir l'interface locale demandée et à la relier à l'API cloud.
5. **Article de blog.** L'[article illustré](article_benchmark.md) compare les approches classique, récurrente et Transformer, puis décrit leur suivi MLOps. Il reste à vérifier les éventuelles exigences de format de la plateforme avant soumission.
6. **Présentation.** Le support de soutenance comprend le protocole, les quatre familles et leurs résultats, MLOps et l'architecture du prototype. Ajouter ou présenter les preuves des commits et tests GitHub Actions ainsi que les traces et le déclenchement de l'alerte Application Insights. Préparer une démonstration de l'API et du modèle avancé.

## À préparer pour la démonstration

- Un tweet en anglais et son résultat `/predict`, puis un feedback incorrect lié au `prediction_id`.
- Dans MLflow, les paramètres, métriques, artefacts et résultats des runs sélectionnés.
- Dans GitHub, le dépôt, un commit et une exécution Actions montrant les tests et le déploiement.
- Dans Application Insights, les traces `incorrect_prediction` et l'historique du déclenchement de l'alerte.
- L'enregistrement de la démonstration cloud pendant la soutenance, conformément aux consignes.

Un feedback est un avis utilisateur, pas une étiquette vérifiée. Plusieurs feedbacks sur une même prédiction sont comptés séparément. La télémétrie étant asynchrone, il faut lui laisser le temps d'arriver avant de vérifier l'alerte.

## Nommage pour la remise

Les consignes demandent une archive `Titre_du_projet_nom_prénom.zip`. Chaque livrable doit suivre le modèle `Nom_Prénom_numéro_nom_du_livrable_MMAAAA`, où `MMAAAA` est le mois et l'année de démarrage du projet. Par exemple :

```text
Diagne_Mouhamadou_1_API_112026
Diagne_Mouhamadou_2_scripts_notebook_modelisation_112026
Diagne_Mouhamadou_3_dossier_code_112026
Diagne_Mouhamadou_4_interface_test_API_112026
Diagne_Mouhamadou_5_blog_112026
Diagne_Mouhamadou_6_presentation_112026
```

La date `112026` et le nom `Diagne_Mouhamadou` correspondent aux indications fournies pour cette remise. Un nom d'archive adapté est `Analyse_de_sentiments_Deep_Learning_Diagne_Mouhamadou.zip`. Avant de créer l'archive définitive, vérifier son contenu et exclure les secrets, caches, environnements virtuels et données non destinées à être redistribuées. Les livrables indiqués comme restant à compléter ne doivent pas être considérés comme finalisés simplement parce qu'un dossier porte le bon nom.
