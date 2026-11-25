
import pandas as pd
import numpy as np


class PersistenceBaseline:
    """
    Jednoduchy referencny model pre predikciu PM2.5.

    Predpoved je rovna poslednej dostupnej
    nameranej koncentracii.
    """

    def __init__(self):
        """Inicializacia baseline modelu."""
        pass

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Vrati aktualne hodnoty PM2.5 ako predikcie.

        X: Tabulka vstupnych atributov.
        """

        # Vyberieme aktualnu koncentraciu PM2.5.
        predictions = X["pm25"].to_numpy(copy=True)

        # Vratime predikovane hodnoty.
        return predictions
