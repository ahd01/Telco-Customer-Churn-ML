import pandas as pd
import mlflow
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import recall_score

def train_model(df:pd.DataFrame, target_col:str):
    
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
    model = XGBClassifier(
        random_state = 42,
        max_depth = 6,
        learning_rate = 0.1,
        n_estimators = 300,
        n_jobs = 1,
        eval_metrics = "logloss"
    )

    with mlflow.start_run():
        #train model
        model.fit(X_train,y_train)
        predictions = model.predict(X_test)
        acc = accuracy_score(y_test,predictions)
        rec = recall_score(y_test,predictions)

        mlflow.log_param("n_estimators", 300)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("recall", rec)
        mlflow.xgboost.load_model(model, "model")

        #log dataset to appear in mlflow log 
        train_ds = mlflow.data.from_pandas(df, source="training_data")
        mlflow.log_input(train_ds, context="training")

        print(f"model trained with accuracy {acc:4.f} and with recall {rec:4.f}")