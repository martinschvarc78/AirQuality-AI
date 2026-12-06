
"""
AirQuality AI - kontrola ulozenych modelov.

Overi, ci sa modely daju nacitat a pouzit
bez opakovaneho trenovania.
"""

from pathlib import Path

import joblib
import pandas as pd

from src.feature_engineering import FeatureEngineering


def main() -> None:
    """Overi nacitanie a funkcnost ulozenych modelov.

    Rucna kontrola serializovanych modelov na prvych piatich dostupnych testovacich vstupoch
    pre kazdy horizont. Vypis sluzi na kontrolu nacitania a kompatibility vstupu. Skript
    nepocita metriky.
    """

    print("=== Kontrola ulozenych modelov ===")

    # Nacitame spracovany dataset.
    data = pd.read_csv(
        "data/processed/air_quality_2021_2025.csv",
        parse_dates=["datetime"]
    )

    # Zabezpecime UTC casove pasmo.
    data["datetime"] = pd.to_datetime(
        data["datetime"],
        utc=True
    )

    # Vytvorime objekt na pripravu vstupov.
    feature_engineering = FeatureEngineering()

    # Zatial overime iba nacitanie jednotlivych modelov.
    for horizon in [1, 6, 24]:

        # Zostavime cestu k modelu.
        model_path = Path(
            f"outputs/models/model_{horizon}h.joblib"
        )

        # Skontrolujeme existenciu suboru.
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model neexistuje: {model_path}"
            )

        # Nacitame vlastny natrenovany model.
        model = joblib.load(model_path)

        # Pripravime atributy pre dany horizont.
        features = feature_engineering.build(
            data,
            horizon=horizon
        )

        # Vyberieme testovacie obdobie.
        _, test = feature_engineering.prepare_final_split(
            features
        )

        # Pripravime vstupy a cielove hodnoty.
        X_test, _ = feature_engineering.prepare_xy(test)

        # Rucna kontrola ma napevno variant C. Predikcia tu predpoklada, ze vsetky nacitane
        # modely boli natrenovane s tymito desiatimi stlpcami.
        X_test = feature_engineering.select_features(
            X_test,
            "C"
        )

        # Vytvorime predikcie prvych piatich vzoriek.
        predictions = model.predict(X_test.head(5))

        print(f"\nModel pre horizont {horizon}h:")
        print(f"Typ modelu: {type(model).__name__}")
        print("Prvych 5 predikcii:")

        for prediction in predictions:
            print(f"{prediction:.2f} µg/m³")

    print("\nVsetky modely boli uspesne nacitane.")


if __name__ == "__main__":
    main()
