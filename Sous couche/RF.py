from sklearn.ensemble import RandomForestClassifier
from common import SEED, load_data, impute, evaluate, save_model

X_train, y_train, X_test, y_test, le = load_data()
imputer, X_train, X_test = impute(X_train, X_test)    # sklearn n'accepte pas les NaN

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,            # limite (ex. 20) si trop lent ou surapprentissage
    min_samples_leaf=2,
    max_features="sqrt",
    class_weight="balanced",
    random_state=SEED,
    n_jobs=-1,
)
model.fit(X_train, y_train)

evaluate(model, X_test, y_test, le, X_train.columns)
save_model("rf_model.joblib", model, le, X_train.columns, imputer)
