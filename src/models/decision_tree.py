
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeRegressor

from src.models.prediction_model import PredictionModel


class DecisionTreeModel(PredictionModel):
    """
    Predikcny model zalozeny na rozhodovacom strome.

    Strom sa uci prahy atributov, ktore rozdeluju treningove priklady na skupiny s
    podobnejsim cielom. Pri predikcii riadok prechadza podmienkami do listu, ktory pri
    predvolenom kriteriu vrati priemer cielov v danom liste.

    Trieda dedi rozhranie PredictionModel a kompoziciou drzi vlastny Pipeline v self.model.
    Hlavny skript vola train a predict polymorfne pre vsetky tri modely. Regresia vracia
    ciselnu koncentraciu, kym klasifikacia priraduje triedu.
    """

    def __init__(self):
        """
        Inicializuje rozhodovaci strom a pripravu dat.

        max_depth=8 obmedzi hlbku a min_samples_leaf=10 vyzaduje aspon desat vzoriek v kazdom
        liste. Obe hranice tlmia prisposobenie sumu. random_state=42 stabilizuje nahodne
        kroky vyberu rozdelenia.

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
