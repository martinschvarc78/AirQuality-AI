
import numpy as np
import pandas as pd

from src.feature_engineering import FeatureEngineering
from src.models.prediction_model import PredictionModel
from src.models.linear_regression import LinearRegressionModel
from src.models.decision_tree import DecisionTreeModel
from src.models.random_forest import RandomForestModel
from sklearn.exceptions import NotFittedError


def test_model_training():
    """
    Overi trenovanie a predikciu vsetkych troch modelov.

    Synteticke periodicity z list comprehension pouzivaju i % n ako zvysok po deleni, takze
    sa koncentracie opakuju. Kontrola cieli na dedicnost, spolocne rozhranie a schopnost
    vratit konecne cisla. Metriky presnosti sa na tychto treningovych riadkoch neoveruju.
    """

    # Vytvorime 50 hodin testovacich merani.
    pm25_values = []
    pm10_values = []
    no2_values = []
    o3_values = []

    for i in range(50):
        pm25_values.append(float(10 + i % 10))
        pm10_values.append(float(15 + i % 8))
        no2_values.append(float(8 + i % 6))
        o3_values.append(float(40 + i % 12))

    data = pd.DataFrame({
        "datetime": pd.date_range(
            "2025-01-01",
            periods=50,
            freq="h",
            tz="UTC"
        ),
        "pm25": pm25_values,
        "pm10": pm10_values,
        "no2": no2_values,
        "o3": o3_values
    })

    # Pripravime vstupne a cielove hodnoty.
    feature_engineering = FeatureEngineering()

    features = feature_engineering.build(
        data,
        horizon=1
    )

    X, y = feature_engineering.prepare_xy(features)

    # Pouzijeme variant C s desiatimi atributmi.
    X = feature_engineering.select_features(X, "C")

    # Triedy vsetkych predikcnych modelov.
    model_classes = [
        LinearRegressionModel,
        DecisionTreeModel,
        RandomForestModel
    ]

    for model_class in model_classes:

        # Vytvorime objekt modelu.
        model = model_class()

        # Overime dedicnost z abstraktnej triedy.
        assert isinstance(model, PredictionModel)

        # Natrenujeme model na testovacich datach.
        model.train(X, y)

        # iloc[:5] vezme prve pat riadkov podla pozicie. np.isfinite vytvori masku, ktora
        # odmietne NaN aj nekonecno, a all() potvrdi platnost kazdej predikcie.
        predictions = model.predict(X.iloc[:5])

        # Model musi vratit 5 predikcii.
        assert len(predictions) == 5

        # Predikcie musia byt platne cisla.
        assert np.isfinite(predictions).all()

        print(f"Test {model_class.__name__}: OK")

    print("\nTest trenovania a predikcie: OK")


def test_untrained_model():
    """
    Overi, ze model nemoze predikovat pred natrenovanim.

    Jediny riadok ma spravnych desat stlpcov, aby test cielil na chybajuci nauceny stav. Pre
    kazdu novu instanciu sa ocakava NotFittedError. Ak predict prejde, vetva else zlyha cez
    assert False.
    """

    # Vytvorime jeden testovaci zaznam.
    X = pd.DataFrame({
        "pm25": [10.0],
        "pm25_lag1": [9.0],
        "pm25_lag3": [8.0],
        "pm25_lag6": [7.0],
        "hour": [12],
        "day_of_week": [2],
        "month": [1],
        "pm10": [15.0],
        "no2": [8.0],
        "o3": [40.0]
    })

    model_classes = [
        LinearRegressionModel,
        DecisionTreeModel,
        RandomForestModel
    ]

    for model_class in model_classes:

        # Vytvorime novy, nenatrenovany model.
        model = model_class()

        try:
            # Pokusime sa predikovat bez trenovania.
            model.predict(X)

        except NotFittedError:
            print(
                f"Test nenatrenovaneho "
                f"{model_class.__name__}: OK"
            )

        else:
            assert False, (
                f"{model_class.__name__} "
                "povolil predikciu bez trenovania."
            )


if __name__ == "__main__":
    test_model_training()
    test_untrained_model()

    print("\nVsetky testy predikcnych modelov boli uspesne.")
