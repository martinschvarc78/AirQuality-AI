
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression

from src.models.prediction_model import PredictionModel


class LinearRegressionModel(PredictionModel):
    """
    Predikcny model zalozeny na linearnej regresii.

    Model predpoveda spojitu koncentraciu ako sucet konstanty a vazenych hodnot atributov.
    LinearRegression hlada koeficienty minimalizaciou suctu stvorcov rezidui. Jeden
    koeficient vyjadruje zmenu predikcie pri jednotkovej zmene atributu za ostatnych pevnych
    vstupov.

    Trieda dedi rozhranie PredictionModel a kompoziciou drzi vlastny Pipeline v self.model.
    Hlavny skript vola train a predict polymorfne pre vsetky tri modely. Regresia vracia
    ciselnu koncentraciu, kym klasifikacia priraduje triedu.
    """

    def __init__(self):
        """
        Inicializacia regresneho modelu.

        LinearRegression() pouziva predvolene nastavenia a odhaduje aj konstantu. Linearna
        forma urcuje, ake vztahy dokaze model zachytit.

        Pipeline drzi postupnost pomenovanych krokov. SimpleImputer nahradza chybajuce vstupy
        medianom prislusneho stlpca. Obe casti su spojene, aby pri predikcii platil rovnaky
        postup ako pri trenovani.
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

        X je tabulka s vybranym variantom atributov a y je rovnako zoradena Series cielov.
        Pipeline.fit najprv odhadne mediany len na dodanom treningu, transformuje X a
        natrenuje regresor na transformovanych riadkoch a y. Stav sa ulozi v self.model.
        Anotacia None vyjadruje, ze volajuci nedostane navratovu hodnotu.
        """

        # Fitujeme imputer aj regresiu iba na treningu.
        self.model.fit(X, y)

    def predict(
        self,
        X: pd.DataFrame
    ) -> np.ndarray:
        """
        Vytvori predikcie PM2.5.

        X musi mat rovnake stlpce a poradie ako pri trenovani. Pipeline pouzije uz naucene
        mediany bez noveho fitovania a vrati NumPy pole, v ktorom i-ta predikcia patri i-temu
        riadku. Pred uspesnym trenovanim vyvola scikit-learn NotFittedError.
        """

        # Pouzijeme uz natrenovany model.
        return self.model.predict(X)
