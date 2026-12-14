import optuna 
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score

def tune_model(X, y):

    def objective(trail):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 300, 800),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
            "random_state": 42,
            "n_jobs": -1,
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "eval_metric": 'logloss',
            "reg_lambda": trial.suggest_float("reg_lambda", 0, 5),
            "reg_alpha": trial.suggest_float("reg_alpha", 0, 5)
        }
        model = XGBClassifier(**param)
        scores = cross_val_score(model, X, y, cv=3, scoring="recall")
        return scores.mean

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=20)
    print("Best parametrs: ", study.best_params)
    return study.best_params