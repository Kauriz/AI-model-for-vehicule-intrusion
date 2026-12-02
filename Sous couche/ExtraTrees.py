# pip install scikit-learn pandas numpy joblib
 
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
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
 
# 4. VALEURS MANQUANTES
# Ce modèle n'accepte pas les NaN (selon la version de scikit-learn) : médiane calculée sur le train uniquement.
imputer = SimpleImputer(strategy="median")
X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns)
X_test = pd.DataFrame(imputer.transform(X_test), columns=X_train.columns)
 
# 5. MODÈLE
# Pas de normalisation nécessaire : les arbres ne sont pas sensibles à l'échelle des variables.
# Extra Trees : seuils de découpe tirés au hasard, pas de bootstrap par défaut.
model = ExtraTreesClassifier(
    n_estimators=200,
    max_depth=None,            # limite (ex. 20) si trop lent ou surapprentissage
    min_samples_leaf=2,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
 
# 6. ENTRAÎNEMENT (pas d'early stopping : tout le train est utilisé)
model.fit(X_train, y_train)
 
# 7. ÉVALUATION SUR LE FICHIER DE TEST
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred, target_names=le.classes_, digits=4, labels=range(len(le.classes_)), zero_division=0))
print(confusion_matrix(y_test, y_pred, labels=range(len(le.classes_))))
 
# 8. IMPORTANCE DES VARIABLES
imp = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
print(imp.head(15))
 
# 9. SAUVEGARDE
joblib.dump({"model": model, "imputer": imputer, "label_encoder": le, "columns": list(X_train.columns)}, "et_model.joblib", compress=3)
 
