
import pandas as pd

from src.feature_engineering import FeatureEngineering


def test_lags_and_targets():
    """
    Overi spravnost historickych a cielovych hodnot.

    Hodnota pm25 sa v syntetickom rade rovna pozicii riadka, preto su ocakavane lagy pre
    riadok 6 rovne 5, 3 a 0. Znamy rastuci rad umoznuje odhalit zamenene znamienko posunu
    alebo posun o nespravny pocet riadkov.
    """

    # Vytvorime 40 hodin testovacich merani.
    pm25_values = []

    for i in range(40):
        pm25_values.append(float(i))

    data = pd.DataFrame({
        "datetime": pd.date_range(
            "2025-01-01",
            periods=40,
            freq="h",
            tz="UTC"
        ),
        "pm25": pm25_values,
        "pm10": [10.0] * 40,
        "no2": [20.0] * 40,
        "o3": [30.0] * 40
    })

    feature_engineering = FeatureEngineering()

    # Otestujeme vsetky predikcne horizonty.
    for horizon in [1, 6, 24]:

        features = feature_engineering.build(
            data,
            horizon=horizon
        )

        # V riadku 6 overime historicke merania.
        assert features.loc[6, "pm25_lag1"] == 5.0
        assert features.loc[6, "pm25_lag3"] == 3.0
        assert features.loc[6, "pm25_lag6"] == 0.0

        # Ciel musi byt hodnota z buducej hodiny. Pri pravidelnom rade je jej pozicia 6 +
        # horizon, co sa da priamo previest na ocakavanu koncentraciu.
        assert features.loc[6, "target"] == float(6 + horizon)

        # Overime aj cas cielovej predikcie.
        assert (
            features.loc[6, "target_datetime"]
            == data.loc[6 + horizon, "datetime"]
        )

        # Posledny riadok nema znamu buducu hodnotu.
        assert pd.isna(features.loc[39, "target"])

    print("Test casovych posunov a cielov: OK")

def test_time_split():
    """
    Overi chronologicke rozdelenie dat bez uniku
    cielovych hodnot medzi treningom, validaciou a testom.

    Synteticka suvisla os obsahuje obe hranice. Posledny pripustny ciel je hodinu pred
    hranicou, preto ocakavany cas vstupu odcita horizon + 1. Assert s all() overi podmienku
    pre kazdy riadok, kontroly empty brania prazdnemu uspechu.
    """

    # Vytvorime suvisle hodinove data cez hranice rokov.
    times = pd.date_range(
        "2023-12-30",
        "2025-01-03 23:00",
        freq="h",
        tz="UTC"
    )

    pm25_values = []

    for i in range(len(times)):
        pm25_values.append(float(i))

    data = pd.DataFrame({
        "datetime": times,
        "pm25": pm25_values,
        "pm10": [10.0] * len(times),
        "no2": [20.0] * len(times),
        "o3": [30.0] * len(times)
    })

    feature_engineering = FeatureEngineering()

    train_end = pd.Timestamp("2024-01-01", tz="UTC")
    val_end = pd.Timestamp("2025-01-01", tz="UTC")

    # Overime vsetky tri predikcne horizonty.
    for horizon in [1, 6, 24]:
        features = feature_engineering.build(
            data,
            horizon=horizon
        )

        train, validation, test = (
            feature_engineering.split_data(features)
        )

        # Vsetky tri mnoziny musia obsahovat zaznamy.
        assert not train.empty
        assert not validation.empty
        assert not test.empty

        # Treningove ciele nesmu zasahovat do roku 2024.
        assert (train["target_datetime"] < train_end).all()

        # Validacne vstupy aj ciele patria do roku 2024.
        assert (validation["datetime"] >= train_end).all()
        assert (validation["target_datetime"] < val_end).all()

        # Testovacie vstupy patria do roku 2025.
        assert (test["datetime"] >= val_end).all()

        # Posledny treningovy vstup zavisi od horizontu.
        expected_last_train = train_end - pd.Timedelta(
            hours=horizon + 1
        )

        assert train["datetime"].max() == expected_last_train

        # Podobne posledny validacny vstup.
        expected_last_val = val_end - pd.Timedelta(
            hours=horizon + 1
        )

        assert (
                validation["datetime"].max()
                == expected_last_val
        )

    print("Test chronologickeho rozdelenia dat: OK")


def test_final_split():
    """
    Overi finalne rozdelenie dat na trening a test.
    Treningove ciele nesmu zasahovat do roku 2025.

    Synteticke hodiny okolo prelomu 2024 a 2025 odhalia ciele prekrocujuce zaciatok testu.
    Skuska prepare_xy overuje aj odstranenie neznamych cielov a rovnaky pocet riadkov vo
    vstupoch aj cieloch.
    """

    # Vytvorime hodinove merania cez hranicu rokov.
    times = pd.date_range(
        "2024-12-30",
        "2025-01-03 23:00",
        freq="h",
        tz="UTC"
    )

    pm25_values = []

    for i in range(len(times)):
        pm25_values.append(float(i))

    data = pd.DataFrame({
        "datetime": times,
        "pm25": pm25_values,
        "pm10": [10.0] * len(times),
        "no2": [20.0] * len(times),
        "o3": [30.0] * len(times)
    })

    feature_engineering = FeatureEngineering()

    test_start = pd.Timestamp("2025-01-01", tz="UTC")
    test_end = pd.Timestamp("2026-01-01", tz="UTC")

    for horizon in [1, 6, 24]:

        features = feature_engineering.build(
            data,
            horizon=horizon
        )

        final_train, final_test = (
            feature_engineering.prepare_final_split(features)
        )

        # Obe mnoziny musia obsahovat zaznamy.
        assert not final_train.empty
        assert not final_test.empty

        # Treningove vstupy aj ciele patria pred rok 2025.
        assert (final_train["datetime"] < test_start).all()
        assert (final_train["target_datetime"] < test_start).all()

        # Testovacie vstupy a ciele patria do roku 2025.
        assert (final_test["datetime"] >= test_start).all()
        assert (final_test["target_datetime"] < test_end).all()

        # Posledny treningovy vstup zavisi od horizontu.
        expected_last_train = test_start - pd.Timedelta(
            hours=horizon + 1
        )

        assert (
            final_train["datetime"].max()
            == expected_last_train
        )

        # Pri priprave X a y odstranime nezname ciele.
        X_test, y_test = feature_engineering.prepare_xy(
            final_test
        )

        assert not y_test.isna().any()
        assert len(X_test) == len(y_test)

    print("Test finalneho rozdelenia dat: OK")


def test_feature_variants():
    """
    Overi vyber vstupnych atributov pre varianty A, B a C.

    Pre vsetky varianty porovnava presne poradie stlpcov aj zachovanie riadkov. Synteticka
    sada spristupni vsetky kandidatske atributy. Neexistujuci variant D musi skoncit cez
    ValueError.
    """

    # Vytvorime testovacie hodinove merania.
    pm25_values = []

    for i in range(30):
        pm25_values.append(float(i))

    data = pd.DataFrame({
        "datetime": pd.date_range(
            "2025-01-01",
            periods=30,
            freq="h",
            tz="UTC"
        ),
        "pm25": pm25_values,
        "pm10": [15.0] * 30,
        "no2": [8.0] * 30,
        "o3": [40.0] * 30
    })

    feature_engineering = FeatureEngineering()

    # Pripravime vstupne a cielove atributy.
    features = feature_engineering.build(data, horizon=1)
    X, y = feature_engineering.prepare_xy(features)

    # Zakladne atributy variantu A.
    basic_features = [
        "pm25",
        "pm25_lag1",
        "pm25_lag3",
        "pm25_lag6",
        "hour",
        "day_of_week",
        "month"
    ]

    # Ocakavane atributy jednotlivych variantov.
    expected = {
        "A": basic_features,
        "B": basic_features + ["pm10"],
        "C": basic_features + ["pm10", "no2", "o3"]
    }

    # Overime pocet, nazvy a poradie atributov.
    for variant, columns in expected.items():

        selected = feature_engineering.select_features(
            X,
            variant
        )

        assert selected.shape[1] == len(columns)
        assert selected.columns.tolist() == columns
        assert len(selected) == len(X)

    # Neznamy variant musi vyvolat chybu.
    try:
        feature_engineering.select_features(X, "D")
    except ValueError:
        pass
    else:
        assert False, "Neznamy variant nevyvolal ValueError"

    print("Test variantov A, B a C: OK")


if __name__ == "__main__":
    test_lags_and_targets()
    test_time_split()
    test_final_split()
    test_feature_variants()

    print("\nVsetky testy FeatureEngineering boli uspesne.")