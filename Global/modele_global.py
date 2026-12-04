from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

# ==============================================================================
# 1. PARAMÈTRES GLOBAUX (NOMBRE DE CYCLES EN HAUT)
# ==============================================================================
NUM_CYCLES: int = 3          # Nombre de couches / cycles en cascade (ex: 1, 2, 3...)
EARLY_STOP_TOL: float = 0.02 # Arrêt anticipé si le score de validation baisse de plus de ce seuil
RANDOM_STATE: int = 42

PROJECT_ROOT = Path(__file__).resolve().parent
PREPROCESSED_DIR = PROJECT_ROOT / "outputs" / "preprocessed"


# ==============================================================================
# 2. CHARGEMENT DES SOUS-MODÈLES DE VOTRE CAMARADE
# ==============================================================================
SUBMODEL_FILES = {
    "xgboost": PROJECT_ROOT / "XGBoost.py",
    "lightgbm": PROJECT_ROOT / "LightGBM.py",
    "rf": PROJECT_ROOT / "RF.py",
    "extratrees": PROJECT_ROOT / "ExtraTrees.py",
}


def _fallback_estimator(name: str, num_classes: int, seed: int):
    if name == "xgboost":
        return XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            objective="multi:softprob",
            num_class=num_classes,
            eval_metric="mlogloss",
            random_state=seed,
            n_jobs=-1,
        )
    if name == "lightgbm" and LGBMClassifier is not None:
        return LGBMClassifier(
            n_estimators=100,
            learning_rate=0.1,
            objective="multiclass",
            num_class=num_classes,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=100,
            random_state=seed,
            n_jobs=-1,
        )
    if name == "extratrees":
        return ExtraTreesClassifier(
            n_estimators=100,
            random_state=seed,
            n_jobs=-1,
        )
    return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)


def load_submodel(name: str, num_classes: int, seed: int):
    """Charge un sous-modèle depuis le fichier .py du camarade, avec repli si besoin."""
    path = SUBMODEL_FILES.get(name)
    if path is not None and path.exists():
        spec = importlib.util.spec_from_file_location(f"submodel_{name}", str(path))
        if spec and spec.loader:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            # Cherche une fonction fabrique connue
            for fn_name in ("build_model", "get_model", "create_model", "make_model"):
                fn = getattr(module, fn_name, None)
                if callable(fn):
                    try:
                        return fn(num_classes=num_classes, random_state=seed)
                    except TypeError:
                        try:
                            return fn(num_classes)
                        except TypeError:
                            return fn()

            # Cherche une classe exposée dans le module
            for attr_name in dir(module):
                if attr_name.startswith("_"):
                    continue
                obj = getattr(module, attr_name)
                if isinstance(obj, type) and hasattr(obj, "fit") and hasattr(obj, "predict_proba"):
                    try:
                        return obj(random_state=seed)
                    except TypeError:
                        return obj()

    return _fallback_estimator(name, num_classes=num_classes, seed=seed)


# ==============================================================================
# 3. CHARGEMENT DES DONNÉES PRÉTRAITÉES
# ==============================================================================
def load_preprocessed_data(data_dir: Path = PREPROCESSED_DIR):
    train_csv = data_dir / "train_balanced.csv"
    test_csv = data_dir / "test_normalized.csv"
    meta_json = data_dir / "metadata.json"

    if not train_csv.exists() or not test_csv.exists():
        raise FileNotFoundError(
            f"Fichiers introuvables dans {data_dir}. Lancez d'abord preprocessing.py."
        )

    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    drop_cols = {"target_id", "target_label"}
    feature_cols = [c for c in train_df.columns if c not in drop_cols]

    X_train = train_df[feature_cols].to_numpy(dtype=np.float32)
    y_train = train_df["target_id"].to_numpy(dtype=np.int64)

    X_test = test_df[feature_cols].to_numpy(dtype=np.float32)
    y_test = test_df["target_id"].to_numpy(dtype=np.int64)

    if meta_json.exists():
        meta = json.loads(meta_json.read_text(encoding="utf-8"))
        classes = meta.get("classes", [str(i) for i in np.unique(y_train)])
    else:
        classes = [str(i) for i in np.unique(y_train)]

    return X_train, y_train, X_test, y_test, classes


# ==============================================================================
# 4. MODÈLE GLOBAL EN CASCADE (ATBEN)
# ==============================================================================
class CascadeATBEN:
    def __init__(
        self,
        num_cycles: int = NUM_CYCLES,
        num_classes: int = 6,
        early_stop_tol: float = EARLY_STOP_TOL,
        random_state: int = RANDOM_STATE,
    ):
        self.num_cycles = max(1, int(num_cycles))
        self.num_classes = int(num_classes)
        self.early_stop_tol = float(early_stop_tol)
        self.random_state = int(random_state)
        self.layers: list[list] = []
        self.final_estimator = None

    def _predict_layer_avg_proba(self, layer_models: list, X_curr: np.ndarray) -> np.ndarray:
        """Calcule la moyenne des vecteurs de probabilités des 4 sous-modèles."""
        probas_list = []
        for idx, model in enumerate(layer_models):
            if hasattr(model, "predict_proba"):
                p = model.predict_proba(X_curr)
                # Sécurise si une classe est absente dans un fold
                if p.shape[1] != self.num_classes:
                    full_p = np.zeros((len(X_curr), self.num_classes), dtype=np.float64)
                    classes_attr = getattr(model, "classes_", np.arange(p.shape[1]))
                    for j, c_idx in enumerate(classes_attr):
                        if 0 <= int(c_idx) < self.num_classes:
                            full_p[:, int(c_idx)] = p[:, j]
                    p = full_p
                probas_list.append(p)
            else:
                pred = model.predict(X_curr).astype(int)
                one_hot = np.eye(self.num_classes, dtype=np.float64)[pred]
                probas_list.append(one_hot)
        return np.mean(probas_list, axis=0)

    def fit(self, X_raw: np.ndarray, y: np.ndarray):
        self.layers = []
        X_base = X_raw.copy()
        X_curr = X_raw.copy()

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        best_val_score = -1.0

        for cycle in range(self.num_cycles):
            layer_models = [
                load_submodel("xgboost", self.num_classes, self.random_state + cycle * 10 + 1),
                load_submodel("lightgbm", self.num_classes, self.random_state + cycle * 10 + 2),
                load_submodel("rf", self.num_classes, self.random_state + cycle * 10 + 3),
                load_submodel("extratrees", self.num_classes, self.random_state + cycle * 10 + 4),
            ]

            # Évaluation validation croisée sur la couche courante (critère recall/F1 comme l'article)
            oof_proba = np.zeros((len(y), self.num_classes), dtype=np.float64)
            for train_idx, val_idx in skf.split(X_curr, y):
                fold_models = [
                    load_submodel("xgboost", self.num_classes, self.random_state + cycle * 10 + 1),
                    load_submodel("lightgbm", self.num_classes, self.random_state + cycle * 10 + 2),
                    load_submodel("rf", self.num_classes, self.random_state + cycle * 10 + 3),
                    load_submodel("extratrees", self.num_classes, self.random_state + cycle * 10 + 4),
                ]
                for m in fold_models:
                    m.fit(X_curr[train_idx], y[train_idx])
                oof_proba[val_idx] = self._predict_layer_avg_proba(fold_models, X_curr[val_idx])

            val_pred = np.argmax(oof_proba, axis=1)
            val_score = recall_score(y, val_pred, average="macro", zero_division=0)

            if cycle > 0 and (best_val_score - val_score) > self.early_stop_tol:
                print(
                    f"[Cycle {cycle + 1}] Baisse du score de validation ({val_score:.4f} vs {best_val_score:.4f}) -> arrêt en cascade."
                )
                break

            best_val_score = max(best_val_score, val_score)

            # Entraînement complet de la couche sur X_curr
            for m in layer_models:
                m.fit(X_curr, y)
            self.layers.append(layer_models)

            # Connexion en cascade : moyenne des vecteurs de classes + réinjection des features d'origine
            avg_class_vec = self._predict_layer_avg_proba(layer_models, X_curr)
            X_curr = np.hstack([X_curr, avg_class_vec, X_base])

        # Classifieur final sur la représentation enrichie finale
        self.final_estimator = ExtraTreesClassifier(
            n_estimators=150,
            random_state=self.random_state + 999,
            n_jobs=-1,
        )
        self.final_estimator.fit(X_curr, y)
        return self

    def _transform_cascade_test(self, X_raw: np.ndarray) -> np.ndarray:
        X_base = X_raw.copy()
        X_curr = X_raw.copy()
        for layer_models in self.layers:
            avg_class_vec = self._predict_layer_avg_proba(layer_models, X_curr)
            X_curr = np.hstack([X_curr, avg_class_vec, X_base])
        return X_curr

    def predict(self, X_raw: np.ndarray) -> np.ndarray:
        X_final = self._transform_cascade_test(X_raw)
        return self.final_estimator.predict(X_final)

    def predict_proba(self, X_raw: np.ndarray) -> np.ndarray:
        X_final = self._transform_cascade_test(X_raw)
        return self.final_estimator.predict_proba(X_final)


# ==============================================================================
# 5. EXÉCUTION PRINCIPALE
# ==============================================================================
def main() -> None:
    # Optionnel : si outputs/preprocessed n'existe pas encore, vous pouvez décommenter :
    # import preprocessing
    # preprocessing.main()

    X_train, y_train, X_test, y_test, classes = load_preprocessed_data(PREPROCESSED_DIR)
    num_classes = len(classes)

    print(f"Nombre de cycles configuré (NUM_CYCLES) : {NUM_CYCLES}")
    print(f"Dimensions X_train : {X_train.shape}, X_test : {X_test.shape}, classes : {num_classes}")

    model = CascadeATBEN(
        num_cycles=NUM_CYCLES,
        num_classes=num_classes,
        early_stop_tol=EARLY_STOP_TOL,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print(f"Couches réellement exécutées : {len(model.layers)}")
    print("Accuracy :", round(accuracy_score(y_test, y_pred), 4))
    print("Macro Precision :", round(precision_score(y_test, y_pred, average="macro", zero_division=0), 4))
    print("Macro Recall :", round(recall_score(y_test, y_pred, average="macro", zero_division=0), 4))
    print("Macro F1 :", round(f1_score(y_test, y_pred, average="macro", zero_division=0), 4))
    print("Weighted F1 :", round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4))
    print("\nRapport détaillé par classe :")
    print(classification_report(y_test, y_pred, target_names=classes, zero_division=0))


if __name__ == "__main__":
    main()