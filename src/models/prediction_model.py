
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class PredictionModel(ABC):
    """
    Abstraktna zakladna trieda pre predikcne modely.

    Definuje spolocne rozhranie pre trenovanie
    a vytvaranie predikcii.
    """

    @abstractmethod
    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series
    ) -> None:
        """
        Natrenuje model na vstupnych datach X
        a cielovych hodnotach y.
        """
        pass

    @abstractmethod
    def predict(
        self,
        X: pd.DataFrame
    ) -> np.ndarray:
        """
        Vytvori predikcie z pripravenej tabulky X.
        """
        pass
