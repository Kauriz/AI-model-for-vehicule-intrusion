from __future__ import annotations

import importlib.util
import json
import threading
import time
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

# Dépendances optionnelles (le script fonctionne sans, avec un avertissement) :
#   pip install tqdm codecarbon nvidia-ml-py
try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

try:
    from codecarbon import EmissionsTracker, OfflineEmissionsTracker
except ImportError:
    EmissionsTracker = OfflineEmissionsTracker = None

# ==============================================================================
# 1. PARAMÈTRES GLOBAUX (NOMBRE DE CYCLES EN HAUT)
# ==============================================================================
NUM_CYCLES: int = 3          # Nombre de couches / cycles en cascade (ex: 1, 2, 3...)
EARLY_STOP_TOL: float = 0.02 # Arrêt anticipé si le score de validation baisse de plus de ce seuil
RANDOM_STATE: int = 42
N_SPLITS: int = 5            # Nombre de plis de la validation croisée de chaque cycle

# CodeCarbon
CARBON_OFFLINE: bool = False     # True : pas d'appel réseau pour la géolocalisation (utilise COUNTRY_ISO_CODE)
COUNTRY_ISO_CODE: str = "FRA"    # Code ISO du pays (mix électrique), utilisé en mode offline
GPU_SAMPLE_SECS: float = 1.0     # Fréquence d'échantillonnage de l'utilisation GPU

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREPROCESSED_DIR = PROJECT_ROOT / "Preprocessing" / "outputs" / "preprocessed"
OUTPUT_DIR = Path(__file__).resolve().parent     # emissions.csv (CodeCarbon) est écrit ici


# ==============================================================================
# 2. CHARGEMENT DES SOUS-MODÈLES DE VOTRE CAMARADE
# ==============================================================================
SUBMODEL_FILES = {
    "xgboost": PROJECT_ROOT / "XGBoost.py",
    "lightgbm": PROJECT_ROOT / "LightGBM.py",
    "rf": PROJECT_ROOT / "RF.py",
    "extratrees": PROJECT_ROOT / "ExtraTrees.py",
}


def _enable_gpu_if_possible(model, model_name: str):
    if model_name == "xgboost":
        try:
            if hasattr(model, "set_params"):
                model.set_params(device="cuda")
            if hasattr(model, "get_booster"):
                model.get_booster().set_param({"device": "cuda"})
        except Exception:
            try:
                if hasattr(model, "set_params"):
                    model.set_params(device="cpu")
                if hasattr(model, "get_booster"):
                    model.get_booster().set_param({"device": "cpu"})
            except Exception:
                pass
    return model


def _fallback_estimator(name: str, num_classes: int, seed: int):
    if name == "xgboost":
        return _enable_gpu_if_possible(
            XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                objective="multi:softprob",
                num_class=num_classes,
                eval_metric="mlogloss",
                random_state=seed,
                n_jobs=-1,
            ),
            name,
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
                        return _enable_gpu_if_possible(
                            fn(num_classes=num_classes, random_state=seed), name
                        )
                    except TypeError:
                        try:
                            return _enable_gpu_if_possible(fn(num_classes), name)
                        except TypeError:
                            return _enable_gpu_if_possible(fn(), name)

            # Cherche une classe exposée dans le module
            for attr_name in dir(module):
                if attr_name.startswith("_"):
                    continue
                obj = getattr(module, attr_name)
                if isinstance(obj, type) and hasattr(obj, "fit") and hasattr(obj, "predict_proba"):
                    try:
                        return _enable_gpu_if_possible(obj(random_state=seed), name)
                    except TypeError:
                        return _enable_gpu_if_possible(obj(), name)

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
# 3 bis. SUIVI : BARRE DE PROGRESSION, GPU, ÉMISSIONS CARBONE
# ==============================================================================
MODEL_NAMES = ["xgboost", "lightgbm", "rf", "extratrees"]


class GPUMonitor:
    """Échantillonne en arrière-plan l'utilisation des GPU NVIDIA (pynvml / nvidia-ml-py)."""

    def __init__(self, interval: float = GPU_SAMPLE_SECS):
        self.interval = interval
        self.available = False
        self.names: list[str] = []
        self.vram_total: list[float] = []
        self.samples: list[list[tuple]] = []   # par instant, par GPU : (util %, VRAM Mo, temp °C, W)
        self._nvml = None
        self._handles: list = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last = "n/a"

    def start(self) -> "GPUMonitor":
        try:
            import pynvml
            pynvml.nvmlInit()
            count = pynvml.nvmlDeviceGetCount()
            self._nvml = pynvml
            for i in range(count):
                h = pynvml.nvmlDeviceGetHandleByIndex(i)
                name = pynvml.nvmlDeviceGetName(h)
                self.names.append(name.decode() if isinstance(name, bytes) else str(name))
                self.vram_total.append(pynvml.nvmlDeviceGetMemoryInfo(h).total / 2**20)
                self._handles.append(h)
            if not self._handles:
                raise RuntimeError("aucun GPU")
        except Exception as e:
            print(f"[GPU] Aucun GPU NVIDIA exploitable ({type(e).__name__}). "
                  "Installez 'nvidia-ml-py' et vérifiez le pilote NVIDIA (commande nvidia-smi).")
            return self
        self.available = True
        for i, (n, v) in enumerate(zip(self.names, self.vram_total)):
            print(f"[GPU {i}] {n} - {v:.0f} Mo de VRAM")
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _sample(self) -> list[tuple]:
        nv, out = self._nvml, []
        for h in self._handles:
            try:
                util = float(nv.nvmlDeviceGetUtilizationRates(h).gpu)
                mem = nv.nvmlDeviceGetMemoryInfo(h).used / 2**20
                temp = float(nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU))
                try:
                    watts = nv.nvmlDeviceGetPowerUsage(h) / 1000.0
                except Exception:
                    watts = float("nan")
                out.append((util, mem, temp, watts))
            except Exception:
                out.append((float("nan"),) * 4)
        return out

    def _loop(self) -> None:
        while not self._stop.is_set():
            s = self._sample()
            self.samples.append(s)
            self._last = " ".join(f"GPU{i} {v[0]:.0f}%" for i, v in enumerate(s))
            self._stop.wait(self.interval)

    def current(self) -> str:
        return self._last

    def stop(self) -> None:
        if not self.available:
            return
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        try:
            self._nvml.nvmlShutdown()
        except Exception:
            pass

    def report(self) -> None:
        print("\n=== Utilisation GPU ===")
        if not self.available:
            print("Pas de GPU NVIDIA surveillé.")
            return
        if not self.samples:
            print("Phase trop courte : aucun échantillon collecté.")
            return
        arr = np.array(self.samples, dtype=float)    # (instants, gpus, 4)
        mean_utils = []
        for i, name in enumerate(self.names):
            util, mem, temp, watts = (arr[:, i, k] for k in range(4))
            mean_utils.append(np.nanmean(util))
            print(f"GPU {i} ({name}) : utilisation moy. {np.nanmean(util):.1f} % (max {np.nanmax(util):.0f} %) | "
                  f"VRAM max {np.nanmax(mem):.0f}/{self.vram_total[i]:.0f} Mo (tous processus) | "
                  f"temp. max {np.nanmax(temp):.0f} °C | puissance moy. {np.nanmean(watts):.0f} W")
        if max(mean_utils) < 5:
            print("-> GPU quasi inutilisé. Normal ici : RandomForest/ExtraTrees (scikit-learn) ne l'utilisent jamais, "
                  "XGBoost ne s'en sert qu'avec device='cuda', et LightGBM qu'avec une build GPU (device='gpu'/'cuda').")
        else:
            print("-> GPU sollicité pendant l'exécution (probablement par XGBoost/LightGBM).")


class Progress:
    """Barre de progression tqdm (repli : affichage texte) + utilisation GPU en direct."""

    def __init__(self, total: int, gpu: GPUMonitor | None = None, enabled: bool = True):
        self.enabled = enabled
        self.gpu = gpu
        self.info = ""
        self.n = 0
        self.total = total
        self.bar = None
        if enabled and tqdm is not None:
            self.bar = tqdm(total=total, unit="étape", dynamic_ncols=True,
                            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}")
        elif enabled:
            print("(tqdm non installé : 'pip install tqdm' pour la barre de progression)")

    def _postfix(self) -> str:
        parts = [self.info, self.gpu.current() if self.gpu and self.gpu.available else ""]
        return " | ".join(p for p in parts if p)

    def start(self, label: str) -> None:
        if self.bar is not None:
            self.bar.set_description_str(label)
            self.bar.set_postfix_str(self._postfix(), refresh=True)
        elif self.enabled:
            print(f"[{self.n + 1}/{self.total}] {label}", flush=True)

    def advance(self) -> None:
        self.n += 1
        if self.bar is not None:
            self.bar.set_postfix_str(self._postfix(), refresh=False)
            self.bar.update(1)

    def write(self, msg: str) -> None:
        (self.bar.write if self.bar is not None else print)(msg)

    def close(self) -> None:
        if self.bar is not None:
            self.bar.total = self.bar.n          # affiche 100 % même après un arrêt anticipé
            self.bar.refresh()
            self.bar.close()


class CarbonPhase:
    """Mesure l'énergie et les émissions de CO2 d'une phase avec CodeCarbon (with CarbonPhase('nom'): ...)."""

    def __init__(self, name: str):
        self.name = name
        self.tracker = None
        self.emissions_kg = float("nan")
        self.data = None
        self.duration = 0.0

    def __enter__(self) -> "CarbonPhase":
        self._t0 = time.perf_counter()
        if EmissionsTracker is None:
            print("[CodeCarbon] non installé : 'pip install codecarbon'. Phase non mesurée.")
            return self
        try:
            kwargs = dict(project_name=f"ATBEN_{self.name}", output_dir=str(OUTPUT_DIR),
                          output_file="emissions.csv", measure_power_secs=10, log_level="error")
            if CARBON_OFFLINE:
                self.tracker = OfflineEmissionsTracker(country_iso_code=COUNTRY_ISO_CODE, **kwargs)
            else:
                self.tracker = EmissionsTracker(**kwargs)
            self.tracker.start()
        except Exception as e:
            print(f"[CodeCarbon] démarrage impossible ({type(e).__name__}: {e}).")
            self.tracker = None
        return self

    def __exit__(self, *exc) -> None:
        self.duration = time.perf_counter() - self._t0
        if self.tracker is not None:
            try:
                self.emissions_kg = float(self.tracker.stop() or float("nan"))
                self.data = getattr(self.tracker, "final_emissions_data", None)
            except Exception as e:
                print(f"[CodeCarbon] arrêt impossible ({type(e).__name__}: {e}).")


def print_carbon_report(phases: list[CarbonPhase]) -> None:
    print("\n=== Émissions CodeCarbon ===")
    total_g = total_wh = 0.0
    for p in phases:
        if np.isnan(p.emissions_kg):
            print(f"{p.name:<13}: non mesuré ({p.duration:.0f} s)")
            continue
        g = p.emissions_kg * 1000
        d = p.data
        wh = getattr(d, "energy_consumed", float("nan")) * 1000
        split = ""
        if d is not None:
            split = (f" (CPU {getattr(d, 'cpu_energy', 0) * 1000:.2f} / GPU {getattr(d, 'gpu_energy', 0) * 1000:.2f}"
                     f" / RAM {getattr(d, 'ram_energy', 0) * 1000:.2f} Wh)")
        print(f"{p.name:<13}: {g:.3f} g CO2eq | {wh:.2f} Wh{split} | {p.duration:.0f} s")
        total_g += g
        total_wh += 0.0 if np.isnan(wh) else wh
    print(f"{'TOTAL':<13}: {total_g:.3f} g CO2eq | {total_wh:.2f} Wh")
    print(f"Détails cumulés dans : {OUTPUT_DIR / 'emissions.csv'}")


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

    def _new_layer(self, cycle: int) -> list:
        return [load_submodel(name, self.num_classes, self.random_state + cycle * 10 + i)
                for i, name in enumerate(MODEL_NAMES, start=1)]

    def n_steps(self) -> int:
        """Nombre maximal d'étapes (entraînements) pour la barre de progression."""
        return self.num_cycles * (N_SPLITS * len(MODEL_NAMES) + len(MODEL_NAMES)) + 1

    def fit(self, X_raw: np.ndarray, y: np.ndarray, progress: Progress | None = None):
        progress = progress or Progress(0, enabled=False)
        self.layers = []
        X_base = X_raw.copy()
        X_curr = X_raw.copy()

        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=self.random_state)
        best_val_score = -1.0

        for cycle in range(self.num_cycles):
            tag = f"Cycle {cycle + 1}/{self.num_cycles}"
            layer_models = self._new_layer(cycle)

            # Évaluation validation croisée sur la couche courante (critère recall/F1 comme l'article)
            oof_proba = np.zeros((len(y), self.num_classes), dtype=np.float64)
            for fold, (train_idx, val_idx) in enumerate(skf.split(X_curr, y), start=1):
                fold_models = self._new_layer(cycle)
                for name, m in zip(MODEL_NAMES, fold_models):
                    progress.start(f"{tag} | CV pli {fold}/{N_SPLITS} | {name}")
                    m.fit(X_curr[train_idx], y[train_idx])
                    progress.advance()
                oof_proba[val_idx] = self._predict_layer_avg_proba(fold_models, X_curr[val_idx])

            val_pred = np.argmax(oof_proba, axis=1)
            val_score = recall_score(y, val_pred, average="macro", zero_division=0)
            progress.info = f"recall CV {val_score:.4f}"

            if cycle > 0 and (best_val_score - val_score) > self.early_stop_tol:
                progress.write(
                    f"[Cycle {cycle + 1}] Baisse du score de validation ({val_score:.4f} vs {best_val_score:.4f}) -> arrêt en cascade."
                )
                break

            best_val_score = max(best_val_score, val_score)

            # Entraînement complet de la couche sur X_curr
            for name, m in zip(MODEL_NAMES, layer_models):
                progress.start(f"{tag} | entraînement complet | {name}")
                m.fit(X_curr, y)
                progress.advance()
            self.layers.append(layer_models)

            # Connexion en cascade : moyenne des vecteurs de classes + réinjection des features d'origine
            avg_class_vec = self._predict_layer_avg_proba(layer_models, X_curr)
            X_curr = np.hstack([X_curr, avg_class_vec, X_base])

        # Classifieur final sur la représentation enrichie finale
        progress.start("Classifieur final (ExtraTrees)")
        self.final_estimator = ExtraTreesClassifier(
            n_estimators=150,
            random_state=self.random_state + 999,
            n_jobs=-1,
        )
        self.final_estimator.fit(X_curr, y)
        progress.advance()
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

    gpu = GPUMonitor().start()
    progress = Progress(model.n_steps(), gpu=gpu)
    t0 = time.perf_counter()
    try:
        with CarbonPhase("entrainement") as carbon_fit:
            model.fit(X_train, y_train, progress=progress)
    finally:
        progress.close()
    print(f"Entraînement terminé en {time.perf_counter() - t0:.0f} s")

    with CarbonPhase("inference") as carbon_pred:
        y_pred = model.predict(X_test)
    gpu.stop()

    print(f"Couches réellement exécutées : {len(model.layers)}")
    print("Accuracy :", round(accuracy_score(y_test, y_pred), 4))
    print("Macro Precision :", round(precision_score(y_test, y_pred, average="macro", zero_division=0), 4))
    print("Macro Recall :", round(recall_score(y_test, y_pred, average="macro", zero_division=0), 4))
    print("Macro F1 :", round(f1_score(y_test, y_pred, average="macro", zero_division=0), 4))
    print("Weighted F1 :", round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4))
    print("\nRapport détaillé par classe :")
    print(classification_report(y_test, y_pred, target_names=classes, zero_division=0))

    print_carbon_report([carbon_fit, carbon_pred])
    gpu.report()


if __name__ == "__main__":
    main()