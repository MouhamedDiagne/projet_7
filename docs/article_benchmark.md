# Détecter les tweets négatifs : ce que m'a appris un benchmark de quatre modèles

Une compagnie aérienne reçoit chaque jour des messages sur les réseaux sociaux. Certains expriment une insatisfaction qui mérite une réponse rapide ; d'autres sont simplement informatifs ou positifs. Pour le prototype Air Paradis, mon objectif était d'aider à repérer les tweets négatifs, afin de faciliter leur traitement par une équipe humaine.

Quel modèle choisir pour ce premier tri ? Une solution classique, des réseaux de neurones ou un Transformer ? Pour répondre, j'ai comparé quatre familles sur un même jeu de données et avec un protocole commun. Le résultat le plus utile n'est pas seulement le nom du modèle le mieux classé : c'est le compromis entre les messages négatifs manqués et les alertes inutiles qu'il faudra examiner.

## Des tweets historiques pour un problème actuel

Air Paradis ne disposant pas de données clients pour l'étude, j'ai utilisé [Sentiment140](http://help.sentiment140.com/home). Son fichier d'entraînement contient 1,6 million de tweets en anglais, associés à des labels produits par supervision distante. Ces labels sont pratiques pour construire un prototype, mais ne constituent pas une annotation humaine parfaite. Le corpus ne représente pas nécessairement les clients, les sujets ou le vocabulaire actuels de la compagnie.

J'ai constitué un échantillon équilibré de 125 000 tweets, après lecture du fichier en `cp1252` et conversion des labels en deux classes : négative et positive. Une séparation stratifiée, avec la graine 42, a produit 75 000 exemples d'entraînement, 25 000 de validation et 25 000 de test. Cette séparation reste identique pour les quatre familles. Elle permet de comparer leurs résultats dans un cadre commun, sans prétendre éliminer toutes les variations dues au matériel ou aux bibliothèques.

Le texte des réseaux sociaux contient des mentions, des liens, des hashtags, des emojis et des répétitions. Le prétraitement `social_text_v1` rend ces opérations configurables : on peut, par exemple, remplacer une URL ou une mention par un marqueur stable, ou conserver certains signaux de ponctuation. Les profils utilisés sont enregistrés avec les expériences. L'objectif est de réduire le bruit sans faire disparaître systématiquement des indices de sentiment.

## Mesurer ce qui compte pour l'équipe métier

Une bonne accuracy ne garantit pas qu'un système repère correctement les messages négatifs. Pour ce prototype, j'ai donc mis l'accent sur le **rappel de la classe négative** : parmi les tweets réellement négatifs, quelle proportion le modèle signale-t-il ? Une autre mesure, la **précision négative**, répond à la question complémentaire : parmi les tweets signalés négatifs, combien le sont réellement ?

Ces deux mesures entrent en tension. Si le système signale presque tous les messages, il peut manquer peu de tweets négatifs tout en produisant beaucoup d'alertes inutiles. Pour représenter la priorité métier donnée au rappel, j'ai utilisé le **F3 négatif**, un score qui combine précision et rappel en accordant davantage de poids au second. J'ai également calculé le nombre de tweets négatifs manqués pour 1 000 tweets réellement négatifs : cette mesure facilite la discussion avec une équipe non technique.

Le mot « bad buzz » apparaît dans le nom technique de cette dernière mesure. Il faut toutefois être précis : elle compte des tweets négatifs manqués. Elle ne mesure ni la propagation d'un message ni la probabilité qu'une crise de réputation se produise.

## Une méthode de comparaison commune

Pour chaque famille, j'ai commencé par une configuration de référence, ou *baseline*. J'ai ensuite utilisé Optuna pour explorer un nombre limité de configurations. Les candidates ont été entraînées sur le train et évaluées sur la validation au seuil initial de 0,5. La recherche portait sur des paramètres adaptés à chaque famille : par exemple, les n-grammes et la régularisation pour la régression logistique, ou le nombre d'unités et le dropout pour les réseaux récurrents.

Une candidate n'était éligible qu'à partir de 60 % d'accuracy sur validation. Parmi les candidates éligibles, la sélection privilégiait le F3 négatif, puis le nombre de tweets négatifs manqués et l'accuracy en cas d'égalité. La configuration retenue était réentraînée sur le train ; son seuil de décision était ensuite réglé sur la validation. Le test restait réservé à l'évaluation finale de la configuration et du seuil retenus pour chaque famille.

![F3 négatif sur validation pour la baseline et les essais Optuna TF-IDF](../notebooks/tfidf_logreg_results/validation_fbeta_negative.png)

*Figure 1 - Comparaison des essais TF-IDF sur validation, avant réglage final du seuil. Ces valeurs ne sont pas directement comparables aux scores de test après réglage.*

Pour éviter une fuite d'information, le vocabulaire TF-IDF et les tokenizers des modèles récurrents sont ajustés sur le train. Word2Vec est lui aussi entraîné uniquement sur les tweets d'entraînement. Le test n'intervient ni dans la construction de ces vocabulaires ni dans le choix du seuil. Comparer ensuite les familles sur ce même test est utile pour l'étude, mais une décision définitive bénéficierait d'un jeu d'évaluation supplémentaire, indépendant de cette comparaison.

## Quatre façons de représenter les tweets

### TF-IDF et régression logistique : une référence légère

La première approche transforme les mots et expressions en valeurs TF-IDF, puis utilise une régression logistique pour estimer le sentiment. Elle fournit une référence classique, relativement simple à entraîner et à servir. Le pipeline inclut aussi le prétraitement, ce qui facilite sa réutilisation à l'inférence. La recherche compare notamment deux profils de préparation, des unigrammes ou bigrammes, ainsi que plusieurs réglages du classifieur.

Cette approche ne comprend pas une phrase comme le ferait un humain : elle exploite des régularités statistiques dans les termes observés. Elle reste néanmoins un point de comparaison indispensable. Un modèle plus coûteux devrait justifier ce qu'il apporte par rapport à cette référence.

### GloVe et LSTM : des vecteurs préentraînés

La deuxième famille utilise des vecteurs GloVe préentraînés sur des tweets, de 50 dimensions. Un tokenizer construit sur le train transforme les messages en séquences ; les vecteurs, gelés dans les configurations étudiées, alimentent ensuite un LSTM. Ce réseau traite la séquence pour produire un score de sentiment. La recherche explore notamment la longueur des séquences, la taille du vocabulaire et les paramètres du réseau.

L'intérêt est d'utiliser des représentations de mots acquises avant notre tâche. En contrepartie, il faut disposer du fichier d'embeddings, surveiller la couverture du vocabulaire et accepter une chaîne d'entraînement plus lourde que celle de la référence classique.

### Word2Vec et GRU : apprendre les vecteurs sur notre train

Dans la troisième famille, j'ai entraîné Word2Vec en mode Skip-gram sur les seuls tweets du train. Les vecteurs de 100 dimensions obtenus sont ensuite gelés et transmis à une GRU, un autre type de réseau récurrent. Word2Vec est appris une fois, puis les candidates GRU sont comparées avec ce même espace vectoriel.

Cette approche apprend une représentation liée à notre corpus, sans réutiliser directement les poids GloVe. Sa qualité dépend néanmoins de la taille et du contenu du train. Les courbes d'entraînement permettent de suivre l'apprentissage, mais une perte qui diminue sur le train ne prouve pas, à elle seule, une bonne généralisation : il faut la confronter à la validation.

![Évolution de la perte d'entraînement des configurations Word2Vec et GRU](../notebooks/w2v_gru_results/epoch_training_loss.png)

*Figure 2 - Évolution de la perte d'entraînement par époque pour plusieurs configurations Word2Vec + GRU.*

### DistilBERT gelé et tête dense : exploiter le contexte

Enfin, j'ai testé `distilbert-base-uncased`, téléchargé depuis Hugging Face. Contrairement à un embedding statique, son encodeur produit une représentation qui dépend du contexte des mots. Les poids de l'encodeur restent gelés : seule une tête dense de classification est entraînée sur les tweets du projet.

Il s'agit donc d'une utilisation de DistilBERT comme extracteur de représentations, pas d'un fine-tuning complet. Cette solution permet d'étudier l'apport d'un Transformer avec une adaptation limitée, tout en conservant les contraintes de téléchargement, de mémoire et de temps de calcul d'un modèle préentraîné.

## Résultats : détecter davantage, au prix de plus d'alertes

Le tableau suivant présente les résultats des runs sélectionnés sur les mêmes 25 000 tweets de test, après réglage du seuil sur validation. Il y a 12 500 tweets négatifs dans ce jeu de test.

| Famille | F3 négatif | Rappel négatif | Précision négative | Négatifs manqués / 1 000 | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + régression logistique | 0,922 | 98,1 % | 60,0 % | 19,3 | 66,4 % |
| GloVe + LSTM | 0,921 | 98,7 % | 57,6 % | 13,4 | 63,1 % |
| Word2Vec + GRU | 0,922 | 98,2 % | 59,5 % | 18,2 | 65,7 % |
| DistilBERT gelé + tête dense | 0,923 | 99,1 % | 57,2 % | 9,0 | 62,5 % |

DistilBERT obtient ici le meilleur rappel négatif et le F3 le plus élevé, mais les écarts de F3 sont faibles une fois arrondis. Sur les 12 500 tweets réellement négatifs, il en manque 113. Sa matrice révèle aussi l'autre face du choix : 9 263 tweets réellement positifs sont signalés négatifs. Sa précision négative est donc de 57,2 %, ce qui représente une charge de revue importante.

![Matrice de confusion de DistilBERT sur le jeu de test](../notebooks/distilbert_results/test_confusion_matrix%20%283%29.png)

*Figure 3 - DistilBERT sur test : les lignes correspondent aux labels réels, les colonnes aux prédictions. Les labels de la figure utilisent « negative » et « positive » pour les sentiments.*

À titre de comparaison, TF-IDF manque 241 tweets négatifs et signale 8 169 tweets positifs comme négatifs. Il atteint ici une précision négative et une accuracy supérieures à celles de DistilBERT, avec une architecture plus légère. GloVe manque 168 tweets négatifs ; Word2Vec en manque 227. Aucun résultat ne supprime le besoin de fixer avec le client le coût acceptable d'un message manqué et le volume d'alertes que l'équipe peut traiter.

## Du benchmark à un prototype traçable

J'ai développé le projet localement et exécuté les entraînements sur Kaggle pour bénéficier de ses ressources. Pour conserver les résultats au-delà d'une session, j'ai utilisé MLflow avec Databricks : un run parent décrit chaque famille, tandis que des runs enfants enregistrent la baseline, les essais et le réglage du seuil. Paramètres, métriques, durées et artefacts - notamment matrices de confusion, configuration et modèle retenu - restent consultables ensemble.

Cette traçabilité fait partie de la démarche MLOps : relier une prédiction à une version de modèle, à ses données de préparation et à son protocole d'évaluation. Le dépôt Git conserve le code et un workflow GitHub Actions exécute les tests de l'API avant le déploiement sur Azure App Service. L'API charge le modèle et son seuil depuis un run MLflow. Au moment de cette étude, la version déployée utilise la référence TF-IDF ; le mode DistilBERT est prévu dans le code mais doit encore être validé sur le cloud.

L'API enregistre également les avis des utilisateurs. Lorsqu'une prédiction est signalée comme incorrecte, elle peut envoyer une trace à Azure Application Insights. Une règle de supervision compte chaque feedback et peut alerter à partir de trois signalements en cinq minutes. Un feedback n'est toutefois pas une vérité terrain certifiée, et l'envoi de télémétrie est asynchrone : il faut donc interpréter cette alerte comme un signal à examiner, pas comme une mesure complète de la qualité.

## Que faire ensuite ?

La prochaine étape consiste à examiner les signalements, faire vérifier un échantillon par des personnes, puis constituer un jeu de données représentatif des messages réellement reçus par Air Paradis. On pourra y mesurer le rappel, la précision, la charge de revue et la latence avec un seuil discuté avec les équipes métier. Une nouvelle évaluation indépendante permettra de vérifier si le gain observé avec DistilBERT se confirme hors de Sentiment140.

Ce benchmark montre qu'un score unique ne suffit pas à choisir un modèle. DistilBERT détecte ici davantage de tweets négatifs, tandis que TF-IDF offre une référence plus légère et moins d'alertes sur des tweets positifs. Le choix final dépendra des coûts de traitement, des contraintes de déploiement et de la performance sur les données du client.

---

**Sources et reproductibilité.** Le protocole est disponible dans le [notebook de modélisation](../notebooks/modelisation.ipynb) et les documents [TF-IDF](../tracking/04_tfidf_logreg_benchmark.md), [GloVe](../tracking/05_glove_lstm_benchmark.md), [Word2Vec](../tracking/07_word2vec_gru_benchmark.md) et [DistilBERT](../tracking/08_distilbert_frozen_classifier_benchmark.md). Les mesures proviennent des runs parents MLflow de l'expérience `sentiment140-benchmark-v1` : TF-IDF `662938907a94485fa957b0d5e3097e0e`, GloVe `0e58c6d41417482ea015a184f3605ee6`, Word2Vec `a0cc589aa9d0402b89feea6349cb6288` et DistilBERT `053b3a3bba7b4006aa866fda7134ccbd`.
