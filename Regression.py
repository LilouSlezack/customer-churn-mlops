#allumer le serv : python -m mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts


from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# 1. Charger les données et définir la cible.
csv_path = Path(__file__).with_name("WA_Fn-UseC_-Telco-Customer-Churn.csv")
tele = pd.read_csv(csv_path)
tele = tele.drop(columns="customerID")

# Les valeurs vides de TotalCharges deviennent des valeurs manquantes.
tele["TotalCharges"] = pd.to_numeric(tele["TotalCharges"], errors="coerce")

X = tele.drop(columns="Churn")
y = tele["Churn"].map({"No": 0, "Yes": 1})

# 2. Séparer les données en 60 % train, 20 % validation et 20 % test.
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val
)

# 3. Préparer les colonnes numériques et catégorielles.
numeric_columns = X_train.select_dtypes(include="number").columns.tolist()
categorical_columns = X_train.select_dtypes(exclude="number").columns.tolist()

numeric_preprocessing = Pipeline([
    ("imputation", SimpleImputer(strategy="median")),
    ("normalisation", StandardScaler()),
])

preprocessing = ColumnTransformer([
    ("numerique", numeric_preprocessing, numeric_columns),
    ("categoriel", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
])

# 4. Entraîner un modèle et enregistrer ses résultats dans le run actif.
def entrainer_et_enregistrer(params):
    model = Pipeline([
        ("pretraitement", clone(preprocessing)),
        ("regression", LogisticRegression(**params)),
    ])
    model.fit(X_train, y_train)

    # Le test reste réservé à l'évaluation finale.
    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)[:, 1]
    metriques = {
        "accuracy": accuracy_score(y_val, y_pred),
        "precision": precision_score(y_val, y_pred, zero_division=0),
        "recall": recall_score(y_val, y_pred, zero_division=0),
        "f1": f1_score(y_val, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_val, y_proba),
    }
    mlflow.log_params(params)
    mlflow.log_metrics(metriques)

    # Sauvegarder le pipeline complet avec son prétraitement.
    mlflow.sklearn.log_model(model, name="model", skops_trusted_types=["numpy.dtype"])

    # Enregistrer les deux graphiques dans les artefacts du run.
    with TemporaryDirectory() as dossier:
        chemin_roc = Path(dossier) / "courbe_roc.png"
        roc = RocCurveDisplay.from_predictions(y_val, y_proba)
        roc.figure_.savefig(chemin_roc)
        plt.close(roc.figure_)
        mlflow.log_artifact(str(chemin_roc))

        chemin_matrice = Path(dossier) / "matrice_confusion.png"
        matrice = ConfusionMatrixDisplay.from_predictions(y_val, y_pred)
        matrice.figure_.savefig(chemin_matrice)
        plt.close(matrice.figure_)
        mlflow.log_artifact(str(chemin_matrice))

    return metriques


# 5. Tester une configuration et renvoyer le F1 de validation à Optuna.
def objective(trial):
    params = {
        "C": trial.suggest_float("C", 0.001, 100.0, log=True),
        "solver": trial.suggest_categorical("solver", ["liblinear", "lbfgs"]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "penalty": "l2",
        "max_iter": 1000,
        "random_state": 42,
    }

    with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True) as child_run:
        metriques = entrainer_et_enregistrer(params)
        trial.set_user_attr("mlflow_run_id", child_run.info.run_id)

    return metriques["f1"]


if __name__ == "__main__":
    mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")
    mlflow.set_experiment("Telco_Customer_Churn_Optuna")

    with mlflow.start_run(run_name="LogisticRegression_baseline"):
        scores_baseline = entrainer_et_enregistrer({
            "C": 1.0,
            "solver": "lbfgs",
            "class_weight": None,
            "max_iter": 1000,
        })

    print("Régression logistique — scores de référence sur la validation")
    for metric, score in scores_baseline.items():
        print(f"{metric}: {score:.4f}")

    study_name = "study_LogisticRegression"
    with mlflow.start_run(run_name=study_name):
        study = optuna.create_study(
            study_name=study_name,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42),
        )
        study.optimize(objective, n_trials=30)

        meilleur_trial = study.best_trial
        mlflow.log_params(meilleur_trial.params)
        mlflow.log_metric("best_f1", meilleur_trial.value)
        mlflow.set_tag("best_trial_run_id", meilleur_trial.user_attrs["mlflow_run_id"])
        for trial in study.trials:
            mlflow.log_metric("f1_validation", trial.value, step=trial.number)

    print(f"Meilleur essai Optuna : trial_{meilleur_trial.number}")
    print(f"Meilleur F1 de validation : {meilleur_trial.value:.4f}")
    print(f"Meilleurs hyperparamètres : {meilleur_trial.params}")
