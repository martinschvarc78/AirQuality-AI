
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class PredictionModel(ABC):
    """
    Abstraktna zakladna trieda pre predikcne modely.

    Definuje spolocne rozhranie pre trenovanie
    a vytvaranie predikcii.

    ABC a znacky abstractmethod brania vytvoreniu instancie, kym potomok neimplementuje obe
    metody. Skripty tak mozu vymienat algoritmus pri rovnakom volani train(X, y) a
    predict(X). Spolocna trieda definuje zmluvu, stav a konkretne vypocty patria potomkom.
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

        X obsahuje jeden riadok atributov pre kazdy prvok y. y je rad buducich skutocnych
        koncentracii pouzitych ako spravne odpovede pri uceni. Uspesne volanie zmeni stav
        modelu a vrati None.
        """
        pass

    @abstractmethod
    def predict(
        self,
        X: pd.DataFrame
    ) -> np.ndarray:
        """
        Vytvori predikcie z pripravenej tabulky X.

        X predstavuje nove riadky v treningovej strukture. Implementacia vracia jednorozmerne
        pole NumPy s jednou ciselnou predikciou na riadok. Typove anotacie dokumentuju zmluvu
        a Python automaticky nevynucuje tieto typy.
        """
        pass
