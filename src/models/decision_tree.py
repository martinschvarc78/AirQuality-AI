
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeRegressor

from src.models.prediction_model import PredictionModel


class DecisionTreeModel(PredictionModel):
    """
    Predikcny model zalozeny na rozhodovacom strome.
    """

    def __init__(self):
        """
        Inicializuje rozhodovaci strom a pripravu dat.
        """

        # Vytvorime spracovatelsky retazec.
        self.model = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "tree",
                DecisionTreeRegressor(
                    max_depth=8,
                    min_samples_leaf=10,
                    random_state=42
                )
            )
        ])

    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series
    ) -> None:
        """
        Natrenuje rozhodovaci strom na treningovych datach.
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
