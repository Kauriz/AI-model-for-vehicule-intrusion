"""Partie commune aux 4 modèles : données, nettoyage, évaluation, sauvegarde, prédiction."""

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# --- Configuration commune (à modifier ici une seule fois) ---
TRAIN_PATH = "../Preprocessing/outputs/preprocessed/train_balanced.csv"
TEST_PATH = "../Preprocessing/outputs/preprocessed/test_normalized.csv"
TARGET = "target_label"
# Colonnes supprimées : identifiants / fuite de données
LEAKY = ["Flow ID", "Source IP", "Source Port", "Destination IP", "Timestamp"]
SEED = 42


# --- Données ---
def clean_columns(cols):
    """Espaces parasites + caractères interdits par LightGBM ('/', espaces...). Même noms pour tous les modèles."""
    return pd.Index(cols).str.strip().str.replace(r"[^0-9a-zA-Z_]", "_", regex=True)


def load_clean(path, drop_dup):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    if drop_dup:
        df = df.drop_duplicates()                      # doublons retirés du train uniquement
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=[TARGET])
    df = df.drop(columns=[c for c in LEAKY if c in df.columns])
    feats = [c for c in df.columns if c != TARGET]
    df[feats] = df[feats].astype("float32")            # moitié moins de RAM
    df.columns = [TARGET if c == TARGET else n for c, n in zip(df.columns, clean_columns(df.columns))]
    return df


def load_data():
    """Retourne X_train, y_train, X_test, y_test, label_encoder (appris sur le train uniquement)."""
    train = load_clean(TRAIN_PATH, drop_dup=True)
    test = load_clean(TEST_PATH, drop_dup=False)

    le = LabelEncoder()
    y_train = le.fit_transform(train[TARGET])
    print("Classes :", dict(zip(le.classes_, le.transform(le.classes_))))

    unknown = ~test[TARGET].isin(le.classes_)
    if unknown.any():
        print(f"ATTENTION : {unknown.sum()} lignes du test ont une classe inconnue du train -> ignorées")
        test = test[~unknown]
    y_test = le.transform(test[TARGET])

    X_train = train.drop(columns=[TARGET])
    X_test = test.drop(columns=[TARGET])[X_train.columns]   # mêmes colonnes, même ordre
    print("Train :", X_train.shape, "| Test :", X_test.shape)
    return X_train, y_train, X_test, y_test, le


def impute(X_train, X_test):
    """Imputation médiane (apprise sur le train). Pour les modèles qui n'acceptent pas les NaN."""
    imputer = SimpleImputer(strategy="median")
    cols = X_train.columns
    X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=cols).astype("float32")
    X_test = pd.DataFrame(imputer.transform(X_test), columns=cols).astype("float32")
    return imputer, X_train, X_test


def split_validation(X_train, y_train, val_size=0.15):
    """Validation prise dans le train (pour l'early stopping). Classes < 5 lignes : gardées dans le train."""
    counts = np.bincount(y_train)
    rare = counts[y_train] < 5
    idx = np.arange(len(y_train))
    idx_tr_main, idx_val = train_test_split(
        idx[~rare], test_size=val_size, random_state=SEED, stratify=y_train[idx[~rare]]
    )
    idx_tr = np.concatenate([idx_tr_main, idx[rare]])
    print("Lignes par classe (train) :", dict(enumerate(counts)))
    return X_train.iloc[idx_tr], y_train[idx_tr], X_train.iloc[idx_val], y_train[idx_val]


# --- Évaluation / sauvegarde ---
def evaluate(model, X_test, y_test, le, columns):
    labels = range(len(le.classes_))
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=le.classes_, digits=4,
                                labels=labels, zero_division=0))
    print(confusion_matrix(y_test, y_pred, labels=labels))
    imp = pd.Series(model.feature_importances_, index=columns).sort_values(ascending=False)
    print(imp.head(15))


def save_model(path, model, le, columns, imputer=None):
    joblib.dump({"model": model, "imputer": imputer, "label_encoder": le, "columns": list(columns)},
                path, compress=3)
    print("Modèle sauvegardé :", path)


# --- Utilisation d'un modèle sauvegardé ---
def predict_file(model_path, csv_path):
    b = joblib.load(model_path)
    df = pd.read_csv(csv_path)
    X = df.copy()
    X.columns = clean_columns(X.columns)
    X = X.replace([np.inf, -np.inf], np.nan).reindex(columns=b["columns"]).astype("float32")
    if b["imputer"] is not None:
        X = pd.DataFrame(b["imputer"].transform(X), columns=b["columns"])
    df["prediction"] = b["label_encoder"].inverse_transform(b["model"].predict(X))
    df["confiance"] = b["model"].predict_proba(X).max(axis=1)
    return df
