# customer-churn-mlops

TP MLOps (gestion de projet IA) : L'objectif est de prédire si un client va quitter son operateur 

Dataset : Telco Customer Churn (sur kaggle)

- Lilou : partie random forest
- Jules : partie regression logistique

## Les fichiers

- data : fichier csv du dataset
- figures : graphique de l'analyse exploratoire (nombre de clients par classe de Churn)
- prepare_data.py : la preparation des donnees

Random Forest :
- optuna_random_forest.py : optimisation des hyperparametres de la random forest avec optuna, 30 trials, tout est enregistre dans mlflow
- modele_final.py : le modele final avec les meilleurs hyperparametres, teste sur le test et enregistre dans le registry

Regression logistique :
- Regression.py : optimisation de la regression logistique avec optuna, 30 trials, tout est enregistre dans mlflow (run parent study_LogisticRegression et les runs trial_0 a trial_29), puis le modele final est re entraine sur train + validation et teste sur le test (run LogisticRegression_final_test)
- hyperparametres testes : C entre 0.001 et 100, solver liblinear ou lbfgs, class_weight None ou balanced (penalty l2 et max_iter 1000)


## Installer

conda create -n mlflow-env python=3.12
conda activate mlflow-env
pip install mlflow
pip install optuna

## Lancer le serveur mlflow

Pour Lilou :
conda activate mlflow-env
mlflow ui

ca ouvre mlflow sur http://127.0.0.1:5000

dans les scripts on met :
mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")
mlflow.set_experiment("Telco_Customer_Churn_Optuna")

Pour Jules : 
python -m mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts

ca ouvre aussi mlflow sur http://127.0.0.1:5000, et Regression.py utilise le meme set_tracking_uri et la meme experience Telco_Customer_Churn_Optuna

## Refaire le meilleur modele

1. lancer mlflow ui
2. lancer optuna_random_forest.py (ca fait le run parent study_RandomForest et les 30 runs trial_0 a trial_29)
3. lancer modele_final.py (ça re entraine le modele sur train + validation et ça enregistre dans le registry sous le nom churn_random_forest)
4. pour la comparaison, lancer Regression.py (ca fait le run parent study_LogisticRegression avec les 30 runs trial_0 a trial_29, puis le run LogisticRegression_final_test sur le test)

(attention il faut changer le chemin du csv dans prepare_data.py car c est le chemin de mon ordi)

Random Forest : Le meilleur trial c est le trial_24 avec :
- n_estimators = 242 
- max_depth = 17
- min_samples_split = 11
- min_samples_leaf = 3
- max_features = sqrt
- class_weight = balanced

Resultats sur le test : 
- accuracy = 0.76
- precision = 0.53
- recall = 0.77
- f1 = 0.63
- auc = 0.84

Regression logistique : le meilleur trial c est le trial_27 avec :
- C = 0.0172
- solver = liblinear
- class_weight = balanced
- penalty = l2, max_iter = 1000

Resultats sur le test :

- accuracy = 0.74
- precision = 0.51
- recall = 0.78
- f1 = 0.62
- auc = 0.84

## Comparaison et meilleur modele :
Sur la validation les deux modeles ont presque le meme f1 (0.636 pour la random forest et 0.637 pour la regression), donc on a departage avec le test. Sur le test la random forest est meilleure (f1 0.63 contre 0.62, accuracy 0.76 contre 0.74, precision 0.53 contre 0.51). La regression trouve un peu plus de clients qui partent (recall 0.78 contre 0.77) mais avec plus de fausses alertes. On garde donc la random forest du trial_24, elle est enregistree dans le registry sous le nom churn_random_forest (version 1).
