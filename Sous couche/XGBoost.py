from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
from common import SEED, load_data, split_validation, evaluate, save_model

X_train, y_train, X_test, y_test, le = load_data()    # XGBoost gère les NaN : pas d'imputation
X_tr, y_tr, X_val, y_val = split_validation(X_train, y_train)

# Pas d'objectif précisé : binary:logistic (2 classes) ou multi:softprob (3 classes ou plus).
model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.1,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    early_stopping_rounds=20,
    tree_method="hist",
    random_state=SEED,
    n_jobs=-1,
)
w_tr = compute_sample_weight("balanced", y_tr)        # compense le déséquilibre des classes
model.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=[(X_val, y_val)], verbose=25)

evaluate(model, X_test, y_test, le, X_train.columns)
save_model("xgb_model.joblib", model, le, X_train.columns)
