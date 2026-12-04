import lightgbm as lgb
from lightgbm import LGBMClassifier
from common import SEED, load_data, split_validation, evaluate, save_model

X_train, y_train, X_test, y_test, le = load_data()    # LightGBM gère les NaN : pas d'imputation
X_tr, y_tr, X_val, y_val = split_validation(X_train, y_train)

model = LGBMClassifier(
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=31,
    subsample=0.8,
    subsample_freq=1,         # nécessaire pour que subsample soit pris en compte
    colsample_bytree=0.8,
    class_weight="balanced",
    random_state=SEED,
    n_jobs=-1,
    verbose=-1,
)
model.fit(
    X_tr, y_tr,
    eval_set=[(X_val, y_val)],
    callbacks=[lgb.early_stopping(stopping_rounds=30), lgb.log_evaluation(period=25)],
)

evaluate(model, X_test, y_test, le, X_train.columns)
save_model("lgbm_model.joblib", model, le, X_train.columns)
