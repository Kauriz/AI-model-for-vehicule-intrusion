import json
from pathlib import Path
import numpy as np
import pandas as pd
from codecarbon import EmissionsTracker
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, QuantileTransformer
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_ROOT / "MachineLearningCSV" / "MachineLearningCVE"
OUTPUT_DATA_DIR = PROJECT_ROOT / "outputs" / "preprocessed"
CARBON_LOG_DIR = PROJECT_ROOT / "carbon_logs"

EXPECTED_CLASSES = [
    "Benign",
    "DoS/DDoS",
    "PortScan",
    "Brute Force",
    "Web Attack",
    "Botnet ARES",
]


def normalize_label(raw_label: object) -> str | None:
    """Regroupe les labels bruts de CICIDS2017 dans les 6 catégories de l'article."""
    if not isinstance(raw_label, str):
        return None
    cleaned = (
        raw_label.replace("\x96", "-")
        .replace("–", "-")
        .replace("—", "-")
        .strip()
    )
    cleaned_lower = cleaned.lower()

    if cleaned_lower == "benign":
        return "Benign"
    if cleaned_lower in {
        "dos hulk",
        "dos goldeneye",
        "dos slowloris",
        "dos slowhttptest",
        "ddos",
        "heartbleed",
    }:
        return "DoS/DDoS"
    if cleaned_lower == "portscan":
        return "PortScan"
    if cleaned_lower in {"ftp-patator", "ssh-patator"}:
        return "Brute Force"
    if cleaned_lower.startswith("web attack"):
        return "Web Attack"
    if cleaned_lower == "bot":
        return "Botnet ARES"
    return None


def step1_load_and_clean(
    csv_files: list[Path],
    sample_per_file: int | None = 40000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Charge un échantillon réparti par fichier CSV, regroupe les 6 classes et nettoie."""
    frames = []
    for file_path in csv_files:
        df_part = pd.read_csv(file_path, low_memory=False)
        df_part.columns = df_part.columns.astype(str).str.strip()
        if sample_per_file is not None and len(df_part) > sample_per_file:
            df_part = df_part.sample(n=sample_per_file, random_state=random_state)
        frames.append(df_part)

    df = pd.concat(frames, ignore_index=True)

    if "Label" not in df.columns:
        raise ValueError("La colonne 'Label' est introuvable dans les fichiers CSV.")

    df["Target"] = df["Label"].apply(normalize_label)
    df = df.drop(columns=["Label"]).dropna(subset=["Target"]).copy()

    feature_cols = [c for c in df.columns if c != "Target"]
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=feature_cols).drop_duplicates().reset_index(drop=True)

    non_constant_cols = [c for c in feature_cols if df[c].nunique(dropna=True) > 1]
    return df[non_constant_cols + ["Target"]]


def step2_stratified_subsample(
    df: pd.DataFrame,
    max_per_class: int = 8000,
    min_per_class: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Échantillonnage stratifié et contrôle qu'aucune classe n'est quasi vide."""
    sampled_parts = []
    for cls_name, group in df.groupby("Target", sort=False):
        if len(group) < min_per_class:
            print(
                f"[AVERTISSEMENT] Classe '{cls_name}' : seulement {len(group)} ligne(s) "
                f"trouvée(s) (< {min_per_class}). Augmentez sample_per_file ou vérifiez les CSV."
            )
        n_take = min(len(group), max_per_class)
        sampled_parts.append(group.sample(n=n_take, random_state=random_state))

    return (
        pd.concat(sampled_parts, ignore_index=True)
        .sample(frac=1.0, random_state=random_state)
        .reset_index(drop=True)
    )


def step3_select_features(
    X_train: pd.DataFrame,
    y_train_encoded: np.ndarray,
    num_classes: int,
    corr_threshold: float = 0.90,
    cum_importance_threshold: float = 0.95,
    random_state: int = 42,
) -> list[str]:
    """Filtrage par corrélation puis importance moyenne Random Forest + XGBoost (seuil 95 %)."""
    corr_matrix = X_train.corr().abs()
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    cols_to_drop = [col for col in upper_tri.columns if (upper_tri[col] > corr_threshold).any()]
    X_uncorr = X_train.drop(columns=cols_to_drop)

    if X_uncorr.shape[1] == 0:
        X_uncorr = X_train.copy()

    rf = RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1)
    xgb = XGBClassifier(
        n_estimators=100,
        objective="multi:softprob",
        num_class=num_classes,
        eval_metric="mlogloss",
        random_state=random_state,
        n_jobs=-1,
    )

    rf.fit(X_uncorr, y_train_encoded)
    xgb.fit(X_uncorr, y_train_encoded)

    rf_imp = rf.feature_importances_
    xgb_imp = xgb.feature_importances_

    if rf_imp.sum() > 0:
        rf_imp = rf_imp / rf_imp.sum()
    if xgb_imp.sum() > 0:
        xgb_imp = xgb_imp / xgb_imp.sum()

    avg_importance = pd.Series((rf_imp + xgb_imp) / 2.0, index=X_uncorr.columns).sort_values(
        ascending=False
    )
    total_imp = avg_importance.sum()

    if total_imp <= 0:
        return list(avg_importance.index)

    cum_imp = avg_importance.cumsum() / total_imp
    selected = avg_importance[cum_imp <= cum_importance_threshold].index.tolist()

    if len(selected) < len(avg_importance):
        next_col = avg_importance.index[len(selected)]
        if next_col not in selected:
            selected.append(next_col)

    return selected if selected else list(avg_importance.index)


def step4_normalize(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalisation par QuantileTransformer (ajusté uniquement sur X_train)."""
    n_quantiles = max(2, min(1000, len(X_train)))
    qt = QuantileTransformer(
        n_quantiles=n_quantiles,
        output_distribution="uniform",
        random_state=random_state,
    )
    X_train_norm = pd.DataFrame(
        qt.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )
    X_test_norm = pd.DataFrame(
        qt.transform(X_test),
        columns=X_test.columns,
        index=X_test.index,
    )
    return X_train_norm, X_test_norm

def step5_balance_train(
    X_train: pd.DataFrame,
    y_train_encoded: np.ndarray,
    max_majority_per_class: int = 5000,
    minority_target: int = 2500,
    random_state: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    """RandomUnderSampler sur les classes trop grosses + SMOTE sur les classes minoritaires."""
    class_counts = pd.Series(y_train_encoded).value_counts()

    # 1. Sous-échantillonnage uniquement des classes dépassant max_majority_per_class
    under_strategy = {
        int(cls): max_majority_per_class
        for cls, cnt in class_counts.items()
        if cnt > max_majority_per_class
    }
    if under_strategy:
        rus = RandomUnderSampler(sampling_strategy=under_strategy, random_state=random_state)
        X_curr, y_curr = rus.fit_resample(X_train, y_train_encoded)
    else:
        X_curr, y_curr = X_train.copy(), y_train_encoded.copy()

    # 2. Sur-échantillonnage SMOTE des classes sous minority_target (si >= 2 lignes existent)
    curr_counts = pd.Series(y_curr).value_counts()
    over_strategy = {
        int(cls): minority_target
        for cls, cnt in curr_counts.items()
        if 1 < cnt < minority_target
    }
    if over_strategy:
        smallest_over_count = min(int(curr_counts[cls]) for cls in over_strategy)
        k_neighbors = max(1, min(5, smallest_over_count - 1))
        smote = SMOTE(
            sampling_strategy=over_strategy,
            k_neighbors=k_neighbors,
            random_state=random_state,
        )
        X_curr, y_curr = smote.fit_resample(X_curr, y_curr)

    return pd.DataFrame(X_curr, columns=X_train.columns), y_curr


def save_preprocessed_for_teammate(
    out_dir: str | Path,
    X_train_bal: pd.DataFrame,
    y_train_bal,
    X_test_norm: pd.DataFrame,
    y_test,
    classes: list[str],
    selected_cols: list[str],
) -> Path:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_df = X_train_bal.copy()
    train_df["target_id"] = y_train_bal
    train_df["target_label"] = [classes[i] for i in y_train_bal]

    test_df = X_test_norm.copy()
    test_df["target_id"] = y_test
    test_df["target_label"] = [classes[i] for i in y_test]

    train_df.to_csv(out_path / "train_balanced.csv", index=False)
    test_df.to_csv(out_path / "test_normalized.csv", index=False)

    meta = {
        "classes": classes,
        "selected_features": selected_cols,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
    }
    (out_path / "metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return out_path.resolve()


def main() -> None:
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Dossier d'entrée introuvable : {INPUT_DIR}")

    csv_files = sorted(INPUT_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"Aucun fichier CSV trouvé dans : {INPUT_DIR}")

    CARBON_LOG_DIR.mkdir(parents=True, exist_ok=True)

    tracker = EmissionsTracker(
        project_name="cicids2017_preprocessing_only",
        output_dir=str(CARBON_LOG_DIR),
        output_file="emissions_preprocessing.csv",
        save_to_file=True,
        log_level="error",
    )
    tracker.start()

    df_clean = step1_load_and_clean(csv_files, sample_per_file=40000, random_state=42)
    df_small = step2_stratified_subsample(
        df_clean, max_per_class=8000, min_per_class=10, random_state=42
    )

    le = LabelEncoder()
    X = df_small.drop(columns=["Target"])
    y = le.fit_transform(df_small["Target"])

    # Vérification qu'aucune classe n'a moins de 2 lignes avant train_test_split stratifié
    counts = np.bincount(y)
    if (counts < 2).any():
        rare = {le.classes_[i]: int(c) for i, c in enumerate(counts) if c < 2}
        raise ValueError(
            f"Certaines classes ont moins de 2 exemples après nettoyage : {rare}. "
            "Augmentez sample_per_file (ou mettez sample_per_file=None)."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=42
    )

    selected_cols = step3_select_features(
        X_train, y_train, num_classes=len(le.classes_)
    )
    X_train_sel = X_train[selected_cols]
    X_test_sel = X_test[selected_cols]

    X_train_norm, X_test_norm = step4_normalize(X_train_sel, X_test_sel)
    X_train_bal, y_train_bal = step5_balance_train(
        X_train_norm,
        y_train,
        max_majority_per_class=5000,
        minority_target=2500,
    )

    saved_dir = save_preprocessed_for_teammate(
        out_dir=OUTPUT_DATA_DIR,
        X_train_bal=X_train_bal,
        y_train_bal=y_train_bal,
        X_test_norm=X_test_norm,
        y_test=y_test,
        classes=list(le.classes_),
        selected_cols=selected_cols,
    )
    co2_kg = tracker.stop() or 0.0

    print("Données prêtes pour votre camarade dans :", saved_dir)
    print("Nombre de features retenues :", len(selected_cols))
    print(
        "Distribution train après équilibrage :",
        dict(zip(le.classes_, np.bincount(y_train_bal, minlength=len(le.classes_)))),
    )
    print(f"Émissions prétraitement : {co2_kg * 1000:.6f} g CO2eq")


if __name__ == "__main__":
    main()