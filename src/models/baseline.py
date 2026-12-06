
import pandas as pd
import numpy as np


class PersistenceBaseline:
    """
    Jednoduchy referencny model pre predikciu PM2.5.

    Predpoved je rovna poslednej dostupnej
    nameranej koncentracii.

    Predikcia pre riadok je jeho aktualna PM2.5. Model nema nauceny stav ani train, preto
    nededi z PredictionModel. Skript evaluate_models.py ho porovnava s regresormi cez
    spolocnu operaciu predict na rovnakych testovacich hodinach.
    """

    def __init__(self):
        """Inicializacia baseline modelu."""
        pass

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Vrati aktualne hodnoty PM2.5 ako predikcie.

        X: Tabulka vstupnych atributov.

        X vyzaduje stlpec pm25. to_numpy(copy=True) vrati samostatne pole v poradi riadkov.
        Pripadne NaN sa prenesu do vystupu, preto vyhodnocovaci skript vopred ponecha hodiny
        s dostupnou aktualnou PM2.5.
        """

        # Vyberieme aktualnu koncentraciu PM2.5.
        predictions = X["pm25"].to_numpy(copy=True)

        # Vratime predikovane hodnoty.
        return predictions
