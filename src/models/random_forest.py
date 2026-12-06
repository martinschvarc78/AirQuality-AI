
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor

from src.models.prediction_model import PredictionModel


class RandomForestModel(PredictionModel):
    """
    Predikcny model zalozeny na nahodnom lese.

    Les sklada predikciu z priemeru predikcii viacerych regresnych stromov. Stromy sa pri
    predvolenom bootstrap nastaveni ucia na nahodne vzorkovanych riadkoch s opakovanim.
    Priemer znizuje citlivost na vykyvy jednotlivych stromov.

    Trieda dedi rozhranie PredictionModel a kompoziciou drzi vlastny Pipeline v self.model.
    Hlavny skript vola train a predict polymorfne pre vsetky tri modely. Regresia vracia
    ciselnu koncentraciu, kym klasifikacia priraduje triedu.
    """

    def __init__(self):
        """
        Inicializuje Random Forest a pripravu dat.

        n_estimators=100 urcuje pocet stromov. max_depth=12 a min_samples_leaf=5 obmedzuju
        zlozitost kazdeho stromu. random_state=42 urcuje opakovatelnost vzorkovania a dalsich
        nahodnych krokov. n_jobs=-1 umoznuje scikit-learn pouzit vsetky dostupne procesory.

        Pipeline drzi postupnost pomenovanych krokov. SimpleImputer nahradza chybajuce vstupy
        medianom prislusneho stlpca. Obe casti su spojene, aby pri predikcii platil rovnaky
        postup ako pri trenovani.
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

        X je tabulka s vybranym variantom atributov a y je rovnako zoradena Series cielov.
        Pipeline.fit najprv odhadne mediany len na dodanom treningu, transformuje X a
        natrenuje regresor na transformovanych riadkoch a y. Stav sa ulozi v self.model.
        Anotacia None vyjadruje, ze volajuci nedostane navratovu hodnotu.
        """

        self.model.fit(X, y)

    def predict(
        self,
        X: pd.DataFrame
    ) -> np.ndarray:
        """
        Vytvori predikcie buducej koncentracie PM2.5.

        X musi mat rovnake stlpce a poradie ako pri trenovani. Pipeline pouzije uz naucene
        mediany bez noveho fitovania a vrati NumPy pole, v ktorom i-ta predikcia patri i-temu
        riadku. Pred uspesnym trenovanim vyvola scikit-learn NotFittedError.
        """

        return self.model.predict(X)
