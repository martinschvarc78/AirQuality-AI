
"""
AirQuality AI - trenovanie predikcnych modelov.

Samostatny skript pre pripravu a trenovanie
modelov strojoveho ucenia.
"""

from pathlib import Path

import pandas as pd

from src.feature_engineering import FeatureEngineering
import joblib

from src.models.linear_regression import LinearRegressionModel
from src.models.decision_tree import DecisionTreeModel
from src.models.random_forest import RandomForestModel


def load_processed_data() -> pd.DataFrame:
    """
    Nacita spracovany dataset z CSV suboru.

    Vracia DataFrame zo suboru vytvoreneho spracovanim dat. FileNotFoundError oznaci
    chybajuci vstup. parse_dates poziada read_csv o interpretaciu datetime a pd.to_datetime
    nasledne zjednoti hodnoty v UTC.
    """

    # Cesta k vycistenemu datasetu.
    file_path = Path(
        "data/processed/air_quality_2021_2025.csv"
    )

    # Skontrolujeme existenciu suboru.
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Spracovany dataset neexistuje: {file_path}"
        )

    # Nacitame CSV a prevedieme cas na datetime v UTC.
    data = pd.read_csv(
        file_path,
        parse_dates=["datetime"]
    )

    # Overime UTC casove pasmo.
    data["datetime"] = pd.to_datetime(
        data["datetime"],
        utc=True
    )

    return data

def train_final_models(
    data: pd.DataFrame,
    feature_engineering: FeatureEngineering
) -> None:
    """
    Natrenuje najlepsie modely pre jednotlive horizonty
    a ulozi ich na disk.

    data je spracovana hodinova tabulka a feature_engineering je komponent na pripravu
    atributov a casoveho rozdelenia. Pre kazdy riadok best_models.csv vznikne cerstva
    instancia zvoleneho algoritmu. V roku 2024 uz mozeme trenovat, kedze konfiguracia bola
    vybrata. Rok 2025 ostava pre zaverecne hodnotenie.
    """

    # Nacitame najlepsie konfiguracie z validacie.
    best_models = pd.read_csv(
        "outputs/results/best_models.csv"
    )

    # Pripravime priecinok pre natrenovane modely.
    output_folder = Path("outputs/models")
    output_folder.mkdir(parents=True, exist_ok=True)

    # Slovnik dostupnych tried modelov.
    model_classes = {
        "Linear Regression": LinearRegressionModel,
        "Decision Tree": DecisionTreeModel,
        "Random Forest": RandomForestModel
    }

    # Prejdeme najlepsie konfiguracie.
    for _, configuration in best_models.iterrows():

        # Zistime horizont, variant a nazov modelu.
        horizon = int(configuration["horizon"])
        variant = configuration["variant"]
        model_name = configuration["model"]

        print(
            f"\nTrenovanie: {model_name}, "
            f"horizont {horizon}h, variant {variant}"
        )

        # Vytvorime atributy pre dany horizont.
        features = feature_engineering.build(
            data,
            horizon=horizon
        )

        # Rozdelime data na finalny trening a test.
        final_train, _ = (
            feature_engineering.prepare_final_split(features)
        )

        # Pripravime treningove vstupy a ciele.
        X_train, y_train = feature_engineering.prepare_xy(
            final_train
        )

        # Vyberieme pozadovany variant vstupov.
        X_train = feature_engineering.select_features(
            X_train,
            variant
        )

        # Vytvorime instanciu vybraneho modelu.
        model = model_classes[model_name]()

        # Natrenujeme model iba na rokoch 2021-2024.
        model.train(X_train, y_train)

        # Nazov vystupneho suboru.
        filename = f"model_{horizon}h.joblib"

        # joblib.dump serializuje obalovu triedu aj naucene kroky Pipeline. Subor patri ku
        # konfiguracii z CSV pre rovnaky horizont.
        # AirQualityApp a evaluate_models.py ho potom pouziju bez opakovaneho fitovania.
        joblib.dump(
            model,
            output_folder / filename
        )

        print(f"Model ulozeny: {filename}")

    print("\nVsetky finalne modely boli natrenovane.")


def main() -> None:
    """
    Hlavna funkcia treningoveho skriptu.

    Nacita dataset a pre 1 h vypise diagnosticke rozmery treningovych aj testovacich dvojic.
    Samotne trenovanie vykona train_final_models pre horizonty z konfiguracie. Testovacie
    dvojice z diagnostiky sa modelom neodovzdavaju.
    """

    print("=== AirQuality AI - Trenovanie modelov ===")

    # Nacitame uz vycistene a spojene data.
    data = load_processed_data()

    # Vypiseme informacie o datasete.
    print("\nRozmery datasetu:")
    print(data.shape)

    print("\nCasovy rozsah:")
    print(data["datetime"].min())
    print(data["datetime"].max())

    # Vytvorime objekt FeatureEngineering.
    feature_engineering = FeatureEngineering()

    # Pripravime vstupy pre horizont 1 hodina.
    features = feature_engineering.build(
        data,
        horizon=1
    )

    # Rozdelime data na trening a test.
    final_train, final_test = (
        feature_engineering.prepare_final_split(features)
    )

    # Pripravime vstupy a ciele.
    X_train, y_train = feature_engineering.prepare_xy(
        final_train
    )

    X_test, y_test = feature_engineering.prepare_xy(
        final_test
    )

    # Vypiseme rozmery.
    print("\nFinalne treningove data:")
    print(X_train.shape)
    print(y_train.shape)

    print("\nTestovacie data:")
    print(X_test.shape)
    print(y_test.shape)

    # Natrenujeme a ulozime finalne modely.
    print("\n=== Finalne trenovanie modelov ===")

    train_final_models(
        data,
        feature_engineering
    )


if __name__ == "__main__":
    main()
