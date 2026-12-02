# pip install lightgbm scikit-learn pandas numpy joblib

import numpy as np
import pandas as pd
import joblib
import lightgbm as lgb
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

# 1. CHEMINS DES FICHIERS
TRAIN_PATH = "../Preprocessing/outputs/preprocessed/train_balanced.csv"      # adapte les chemins
TEST_PATH = "../Preprocessing/outputs/preprocessed/test_normalized.csv"
TARGET = "target_label"

# Colonnes supprimées : identifiants / fuite de données (IP de l'attaquant constante, etc.)
LEAKY = ["Flow ID", "Source IP", "Source Port", "Destination IP", "Timestamp"]


def load_clean(path, drop_dup):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()               # noms de colonnes avec espaces parasites
    if drop_dup:
        df = df.drop_duplicates()                     # doublons retirés du train uniquement
    df = df.replace([np.inf, -np.inf], np.nan)        # remplace les inf par NaN
    df = df.dropna(subset=[TARGET])
    df = df.drop(columns=[c for c in LEAKY if c in df.columns])
    df.columns = df.columns.str.replace(r"[^0-9a-zA-Z_]", "_", regex=True)  # LightGBM refuse "/" et espaces
    return df


# 2. CHARGEMENT ET NETTOYAGE
train = load_clean(TRAIN_PATH, drop_dup=True)
test = load_clean(TEST_PATH, drop_dup=False)

# 3. ENCODAGE DE LA CIBLE (appris sur le train uniquement)
le = LabelEncoder()
y_train = le.fit_transform(train[TARGET])
print("Classes :", dict(zip(le.classes_, le.transform(le.classes_))))

# Le test ne doit pas contenir de classe absente du train (le modèle ne peut pas la prédire)
unknown = ~test[TARGET].isin(le.classes_)
if unknown.any():
    print(f"ATTENTION : {unknown.sum()} lignes du test ont une classe inconnue du train -> ignorées")
    test = test[~unknown]
y_test = le.transform(test[TARGET])

X_train = train.drop(columns=[TARGET])
X_test = test.drop(columns=[TARGET])
X_test = X_test[X_train.columns]                      # mêmes colonnes, même ordre que le train
print("Train :", X_train.shape, "| Test :", X_test.shape)

# 4. JEU DE VALIDATION (pris dans le train) pour l'early stopping
# Le fichier de test n'est jamais utilisé pendant l'entraînement : il ne sert qu'à l'évaluation finale.
# Les classes très rares (< 5 lignes) restent entièrement dans le train : on ne peut pas les couper en deux,
# et le modèle doit les voir au moins à l'entraînement.
counts = np.bincount(y_train)
rare = counts[y_train] < 5
idx = np.arange(len(y_train))
idx_main = idx[~rare]
idx_tr_main, idx_val = train_test_split(
    idx_main, test_size=0.15, random_state=42, stratify=y_train[idx_main]
)
idx_tr = np.concatenate([idx_tr_main, idx[rare]])
X_tr, y_tr = X_train.iloc[idx_tr], y_train[idx_tr]
X_val, y_val = X_train.iloc[idx_val], y_train[idx_val]
print("Lignes par classe (train) :", dict(zip(le.classes_, counts)))

# 5. MODÈLE (objectif binaire ou multi-classe détecté automatiquement)
model = LGBMClassifier(
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=31,
    subsample=0.8,
    subsample_freq=1,         # nécessaire pour que subsample soit pris en compte
    colsample_bytree=0.8,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)

# 6. ENTRAÎNEMENT
model.fit(
    X_tr, y_tr,
    eval_set=[(X_val, y_val)],
    callbacks=[lgb.early_stopping(stopping_rounds=30), lgb.log_evaluation(period=25)],
)

# 7. ÉVALUATION SUR LE FICHIER DE TEST
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred, target_names=le.classes_, digits=4, labels=range(len(le.classes_)), zero_division=0))
print(confusion_matrix(y_test, y_pred, labels=range(len(le.classes_))))

# 8. IMPORTANCE DES VARIABLES
imp = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
print(imp.head(15))

# 9. SAUVEGARDE
joblib.dump({"model": model, "label_encoder": le, "columns": list(X_train.columns)}, "lgbm_model.joblib", compress=3)