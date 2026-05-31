"""
Stage 3: Model training.
"""

from __future__ import annotations

import pickle

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.utils import ensure_directories, print_section


class ModelTrainer:
    def __init__(self, df_encoded: pd.DataFrame) -> None:
        self.df_encoded = df_encoded
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_train_scaled = None
        self.X_test_scaled = None
        self.scaler = None
        self.lr_model = None
        self.rf_model = None

    def prepare_data(self) -> None:
        print_section("DATA PREPARATION FOR MODELING")

        self.X = self.df_encoded.drop("Attrition", axis=1)
        self.y = self.df_encoded["Attrition"]

        print(f"Features (X) shape: {self.X.shape}")
        print(f"Target (y) shape: {self.y.shape}")
        print("\nTarget distribution:")
        print(self.y.value_counts())

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X,
            self.y,
            test_size=0.2,
            random_state=42,
            stratify=self.y,
        )

        print("\nTrain/Test split")
        print(f"Training set: {self.X_train.shape[0]} rows")
        print(f"Testing set: {self.X_test.shape[0]} rows")

        self.scaler = StandardScaler()
        self.X_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(self.X_train),
            columns=self.X_train.columns,
            index=self.X_train.index,
        )
        self.X_test_scaled = pd.DataFrame(
            self.scaler.transform(self.X_test),
            columns=self.X_test.columns,
            index=self.X_test.index,
        )

        print("[OK] Feature scaling complete")

    def train_logistic_regression(self):
        print_section("LOGISTIC REGRESSION TRAINING")

        self.lr_model = LogisticRegression(random_state=42, max_iter=1000)
        self.lr_model.fit(self.X_train_scaled, self.y_train)

        coef_df = pd.DataFrame(
            {
                "Feature": self.X_train.columns,
                "Coefficient": self.lr_model.coef_[0],
            }
        ).sort_values("Coefficient", key=abs, ascending=False)

        print("[OK] Logistic Regression trained")
        print("Top 10 features by absolute coefficient:")
        print(coef_df.head(10))
        return self.lr_model

    def train_random_forest(self):
        print_section("RANDOM FOREST TRAINING")

        self.rf_model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
        )
        self.rf_model.fit(self.X_train, self.y_train)

        print("[OK] Random Forest trained")
        return self.rf_model

    def save_models(self) -> None:
        print_section("SAVING MODELS")
        ensure_directories("models")

        with open("models/logistic_regression_model.pkl", "wb") as f:
            pickle.dump(self.lr_model, f)
        print("[OK] Saved models/logistic_regression_model.pkl")

        with open("models/random_forest_model.pkl", "wb") as f:
            pickle.dump(self.rf_model, f)
        print("[OK] Saved models/random_forest_model.pkl")

        with open("models/scaler.pkl", "wb") as f:
            pickle.dump(self.scaler, f)
        print("[OK] Saved models/scaler.pkl")

    def training_pipeline(self) -> dict:
        print("\n" + "=" * 60)
        print("STAGE 3: MODEL TRAINING")
        print("=" * 60)

        self.prepare_data()
        self.train_logistic_regression()
        self.train_random_forest()
        self.save_models()

        return {
            "lr_model": self.lr_model,
            "rf_model": self.rf_model,
            "scaler": self.scaler,
            "X_all": self.X,
            "X_train": self.X_train,
            "X_test": self.X_test,
            "X_train_scaled": self.X_train_scaled,
            "X_test_scaled": self.X_test_scaled,
            "y_train": self.y_train,
            "y_test": self.y_test,
        }


if __name__ == "__main__":
    from src.data_preprocessing import preprocess_pipeline

    _, encoded = preprocess_pipeline("data/hr_data.csv")
    ModelTrainer(encoded).training_pipeline()
