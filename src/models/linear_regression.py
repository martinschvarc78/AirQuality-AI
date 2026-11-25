
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression

from src.models.prediction_model import PredictionModel


class LinearRegressionModel(PredictionModel):
    """
    Predikcny model zalozeny na linearnej regresii.
    """

    def __init__(self):
        """
        Inicializacia regresneho modelu.
        """

        # Vytvorime spracovatelsky retazec.
        self.model = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "regression",
                LinearRegression()
            )
        ])

    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series
    ) -> None:
        """
        Natrenuje regresny model.
        """

        # Fitujeme imputer aj regresiu iba na treningu.
        self.model.fit(X, y)

    def predict(
        self,
        X: pd.DataFrame
    ) -> np.ndarray:
        """
        Vytvori predikcie PM2.5.
        """

        # Pouzijeme uz natrenovany model.
        return self.model.predict(X)
