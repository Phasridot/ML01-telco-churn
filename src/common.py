"""ML01 - Protocole experimental commun (V1.2).

Ce module est la SEULE source de verite pour : les donnees, le decoupage
apprentissage/test, la validation croisee, le pretraitement et le format des
resultats. Il n'est modifie que par B. Ne redefinissez rien de tout cela
dans vos notebooks : importez-le.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

COMMON_VERSION = "1.2"

# ---------------------------------------------------------------- chemins
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Telco-Customer-Churn.csv"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

# ------------------------------------------------------------- constantes
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5

NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]   # standardisees
BINARY_COLS = ["SeniorCitizen"]                           # deja 0/1, passthrough
CAT_COLS = [                                              # one-hot
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
SERVICE_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                "TechSupport", "StreamingTV", "StreamingMovies"]

# Metrique principale : F1 de la classe positive (refit="f1").
SCORING = {"f1": "f1", "recall": "recall", "precision": "precision",
          "accuracy": "accuracy", "roc_auc": "roc_auc"}

SCORE_COLUMNS = [
    "model_name", "best_params", "cv_f1_mean", "cv_f1_std", "cv_recall_mean",
    "cv_precision_mean", "cv_accuracy_mean", "cv_roc_auc_mean",
    "fit_time_mean", "score_time_mean",
]


# ------------------------------------------------- donnees (sans apprentissage)
def load_raw(path=None):
    """Lit le CSV brut (7043 lignes, 21 colonnes)."""
    return pd.read_csv(path or DATA_PATH)


def clean(df):
    """Nettoyage par regles fixes (aucun parametre appris) -> (X, y)."""
    df = df.copy()
    assert set(df["Churn"].unique()) == {"Yes", "No"}, "valeurs inattendues dans Churn"

    # TotalCharges : chaines vides -> NaN ; l'imputation (0) est dans le Pipeline.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    assert (df.loc[df["TotalCharges"].isna(), "tenure"] == 0).all(), \
        "NaN de TotalCharges hors tenure = 0"

    # "No internet service" / "No phone service" -> "No" (info deja portee
    # par InternetService et PhoneService).
    for col in SERVICE_COLS:
        df[col] = df[col].replace("No internet service", "No")
    df["MultipleLines"] = df["MultipleLines"].replace("No phone service", "No")

    y = df["Churn"].map({"Yes": 1, "No": 0}).astype(int)
    X = df.drop(columns=["customerID", "Churn"])
    assert set(X.columns) == set(NUM_COLS + BINARY_COLS + CAT_COLS), \
        "colonnes inattendues"
    assert X.drop(columns="TotalCharges").isna().sum().sum() == 0
    return X, y


def get_split(path=None):
    """Decoupage 80/20 stratifie, identique pour tout le monde."""
    X, y = clean(load_raw(path))
    return train_test_split(X, y, test_size=TEST_SIZE,
                            random_state=RANDOM_STATE, stratify=y)


def get_cv():
    """Validation croisee stratifiee a 5 plis, identique pour tout le monde."""
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True,
                           random_state=RANDOM_STATE)


# ------------------------------------------------------------ pretraitement
def build_preprocessor():
    """ColumnTransformer unique, a placer DANS chaque Pipeline."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
        ("scaler", StandardScaler()),
    ])
    categorical = OneHotEncoder(handle_unknown="ignore", drop="if_binary",
                                sparse_output=False)
    return ColumnTransformer(
        transformers=[
            ("num", numeric, NUM_COLS),
            ("bin", "passthrough", BINARY_COLS),
            ("cat", categorical, CAT_COLS),
        ],
        remainder="drop",
        sparse_threshold=0,   # sortie toujours dense
    )


def make_pipeline(classifier):
    """Pipeline complet : pretraitement commun + classifieur."""
    return Pipeline([("prep", build_preprocessor()), ("clf", classifier)])


# ----------------------------------------------------- evaluation par CV
def run_grid_search(pipeline, param_grid, X_train, y_train, n_jobs=-1):
    """GridSearchCV sur le TRAIN uniquement, refit sur le F1 de la classe 1."""
    grid = GridSearchCV(pipeline, param_grid, scoring=SCORING, refit="f1",
                        cv=get_cv(), n_jobs=n_jobs, return_train_score=False)
    return grid.fit(X_train, y_train)


def summarize_grid(grid, model_name):
    """Ligne de resultats (scores de VALIDATION du meilleur jeu de parametres)."""
    i, r = grid.best_index_, grid.cv_results_
    return {
        "model_name": model_name,
        "best_params": json.dumps(grid.best_params_, default=str),
        "cv_f1_mean": r["mean_test_f1"][i],
        "cv_f1_std": r["std_test_f1"][i],
        "cv_recall_mean": r["mean_test_recall"][i],
        "cv_precision_mean": r["mean_test_precision"][i],
        "cv_accuracy_mean": r["mean_test_accuracy"][i],
        "cv_roc_auc_mean": r["mean_test_roc_auc"][i],
        "fit_time_mean": r["mean_fit_time"][i],
        "score_time_mean": r["mean_score_time"][i],
    }


def evaluate_cv(pipeline, X_train, y_train, model_name, params=None):
    """Pour un modele SANS grille (ex. Dummy) : meme CV, meme format."""
    r = cross_validate(pipeline, X_train, y_train, scoring=SCORING,
                       cv=get_cv(), return_train_score=False)
    return {
        "model_name": model_name,
        "best_params": json.dumps(params or {}, default=str),
        "cv_f1_mean": r["test_f1"].mean(), "cv_f1_std": r["test_f1"].std(),
        "cv_recall_mean": r["test_recall"].mean(),
        "cv_precision_mean": r["test_precision"].mean(),
        "cv_accuracy_mean": r["test_accuracy"].mean(),
        "cv_roc_auc_mean": r["test_roc_auc"].mean(),
        "fit_time_mean": r["fit_time"].mean(),
        "score_time_mean": r["score_time"].mean(),
    }


# ------------------------------------------------------------- sauvegarde
def save_result(row):
    """Enregistre results/scores_<model_name>.csv (une ligne)."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"scores_{row['model_name']}.csv"
    pd.DataFrame([row], columns=SCORE_COLUMNS).to_csv(path, index=False)
    return path


def merge_results():
    """(B) Fusionne tous les scores_*.csv en results/model_scores.csv."""
    files = sorted(RESULTS_DIR.glob("scores_*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(RESULTS_DIR / "model_scores.csv", index=False)
    return df


def save_model(pipeline, model_name):
    """Sauvegarde le Pipeline complet (pretraitement + classifieur)."""
    MODELS_DIR.mkdir(exist_ok=True)
    path = MODELS_DIR / f"{model_name}.joblib"
    joblib.dump(pipeline, path)
    return path


def load_model(model_name):
    return joblib.load(MODELS_DIR / f"{model_name}.joblib")


# ---------------------------------------------------------------- controle
def print_split_summary(path=None):
    """A executer par chacun : les 5 lignes doivent etre IDENTIQUES chez A, B, C."""
    X_tr, X_te, y_tr, y_te = get_split(path)
    print("COMMON_VERSION :", COMMON_VERSION)
    print("train / test   :", X_tr.shape, X_te.shape)
    print("churn train    :", round(y_tr.mean(), 4), "| positifs :", int(y_tr.sum()))
    print("premiers index :", X_tr.index[:5].tolist())
