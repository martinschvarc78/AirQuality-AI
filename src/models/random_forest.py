
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor

from src.models.prediction_model import PredictionModel


class RandomForestModel(PredictionModel):
    """
    Predikcny model zalozeny na nahodnom lese.
    """

    def __init__(self):
        """
        Inicializuje Random Forest a pripravu dat.
        """

        # Vytvorime retazec na pripravu dat a trenovanie.
        self.model = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "forest",
                RandomForestRegressor(
                    n_estimators=100,
                    max_depth=12,
                    min_samples_leaf=5,
                    random_state=42,
                    n_jobs=-1
                )
            )
        ])

    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series
    ) -> None:
        """
        Natrenuje Random Forest na treningovych datach.
        """

        self.model.fit(X, y)

    def predict(
        self,
        X: pd.DataFrame
    ) -> np.ndarray:
        """
        Vytvori predikcie buducej koncentracie PM2.5.
        """

        return self.model.predict(X)
