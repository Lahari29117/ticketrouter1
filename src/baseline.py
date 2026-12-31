
import json
import time
from pathlib import Path

import mlflow
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

from src.tracking import setup_mlflow


def main():

    # Load datasets
    train = pd.read_csv("data/processed/train.csv")
    test = pd.read_csv("data/processed/test.csv")

    # Configure MLflow
    setup_mlflow()

    with mlflow.start_run(run_name="baseline-tfidf-random-forest"):

        start_time = time.time()

        # TF-IDF + Random Forest
        clf = make_pipeline(
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2,
                max_features=50000
            ),
            RandomForestClassifier(
                n_estimators=200,
                max_depth=30,
                random_state=42,
                n_jobs=-1,
                class_weight="balanced_subsample"
            )
        )

        # Train
        clf.fit(train["text"], train["queue"])

        # Predict
        pred = clf.predict(test["text"])

        # Evaluate
        metrics = {
            "accuracy": accuracy_score(test["queue"], pred),
            "macro_f1": f1_score(
                test["queue"],
                pred,
                average="macro"
            ),
            "train_seconds": time.time() - start_time
        }

        # Log parameters
        mlflow.log_params({
            "model": "tfidf+random_forest",
            "n_estimators": 200,
            "max_depth": 30,
            "ngram_range": "1-2",
            "max_features": 50000
        })

        # Log metrics
        mlflow.log_metrics(metrics)

    # Save metrics
    Path("metrics").mkdir(exist_ok=True)

    with open("metrics/baseline.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nRandom Forest Results:")
    print(metrics)


if __name__ == "__main__":
    main()
