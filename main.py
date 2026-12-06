"""
Hlavny skript projektu AirQuality AI.

Nacitava a spracovava historicke merania CHMU,
vykonava statisticku a korelacnu analyzu,
vytvara grafy a porovnava regresne modely
pre predikciu koncentracie PM2.5.
"""

import os

from dotenv import load_dotenv
import pandas as pd
import sklearn

# Import nasej vlastnej OOP triedy.
from src.data_loader import DataLoader
from src.data_processor import DataProcessor
from src.data_analyzer import DataAnalyzer
import matplotlib.pyplot as plt
from src.visualizer import Visualizer
from src.feature_engineering import FeatureEngineering
from src.model_evaluator import ModelEvaluator
from src.models.linear_regression import LinearRegressionModel
from src.models.decision_tree import DecisionTreeModel
from src.models.random_forest import RandomForestModel


def check_environment() -> None:
    """
    Nacita premenne prostredia a vypise
    zakladne informacie o knizniciach.

    load_dotenv nacita konfiguraciu a getenv pouzije nahradny text, ked CHMU_STATION_ID
    chyba. Hodnota stanice sa tu vypise. Vyber archivov robi DataLoader cez pevne registracne
    identifikatory.
    """

    # Nacitame premenne zo suboru .env.
    load_dotenv()

    print("=== AirQuality AI: Kontrola prostredia ===")

    # Vypiseme verzie pouzivanych kniznic.
    print(f"Pandas verzia: {pd.__version__}")
    print(f"Scikit-learn verzia: {sklearn.__version__}")

    # Nacitame predvolenu stanicu z prostredia.
    station = os.getenv("CHMU_STATION_ID", "Nenastavene")

    print(f"Predvolena stanica z .env: {station}")


def main() -> None:
    """
    Hlavna funkcia aplikacie.

    Nacitava ZIP archivy pripravene cez prepare_data.py a sklada spracovany CSV. Potom
    vytvori statistiky, korelacie a grafy. Na zaver porovna 3 horizonty x 3 varianty
    atributov x 3 regresory, teda 27 validacnych behov. Modely z tychto behov sa neukladaju.
    best_models.csv odovzda vybrane konfiguracie skriptu train.py.
    """

    # Skontrolujeme prostredie.
    check_environment()

    # Nacitame vsetky dostupne historicke data.
    print("\n=== Nacitanie vsetkych velicin ===")


    loader = DataLoader()
    datasets = loader.load_all()

    print(f"\nPocet nacitanych datasetov: {len(datasets)}")

    # 4. Kontrola kvality vsetkych datasetov
    print("\n=== Kontrola kvality dat ===")

    for (year, pollutant), data in datasets.items():
        # Celkovy pocet zaznamov
        total = len(data)

        # Porovnanie vytvori masku, ktorej sucet pocita True. Tato vstupna diagnostika
        # sleduje kod 9. Platnost casu a cisla sa overuje pri cisteni.
        valid = (data["ID_VALUE_TYPE"] == 9).sum()

        # Pocet ostatnych zaznamov
        invalid = total - valid

        # Percentualny podiel platnych merani
        valid_percent = (valid / total) * 100 if total else 0

        # Vypis vysledkov
        print(
            f"{year} | {pollutant:4} | "
            f"Platne: {valid:5} | "
            f"Neplatne: {invalid:4} | "
            f"Uspesnost: {valid_percent:.2f} %"
        )

    # Spojime vsetky styri veliciny do jedneho datasetu.
    print("\n=== Spojenie merani ===")

    processor = DataProcessor()
    merged_data = processor.merge_pollutants(datasets)

    # Vypiseme prvych pat riadkov.
    print("\nPrvych 5 riadkov:")
    print(merged_data.head())

    # Rozmery vyslednej tabulky.
    print("\nRozmery spojeneho datasetu:")
    print(merged_data.shape)

    # Pocet chybajucich hodnot v kazdej velicine.
    print("\nChybajuce hodnoty:")
    print(merged_data.isna().sum())

    # Overime, ci mame jedinecne casove znacky.
    duplicate_times = merged_data["datetime"].duplicated().sum()

    print("\nDuplicitne casove znacky:")
    print(duplicate_times)

    # diff() odcita od kazdeho casu predchadzajuci cas, preto prvy rozdiel chyba a dropna ho
    # vynecha.
    # Porovnanie s jednou hodinou odhali intervaly, pre ktore by riadkovy posun nezodpovedal
    # hodinovemu.
    time_differences = merged_data["datetime"].diff().dropna()

    missing_intervals = (time_differences != pd.Timedelta(hours=1)).sum()

    print("\nNepravidelne hodinove intervaly:")
    print(missing_intervals)

    # Dataset ulozime iba vtedy, ak kontroly presli.
    if duplicate_times == 0 and missing_intervals == 0:
        processor.save_data(merged_data)
    else:
        print("Dataset nebol ulozeny - chyba casovej osi.")

    # 6. Statisticka analyza kvality ovzdusia
    print("\n=== Statisticka analyza dat ===")

    # Vytvorime objekt triedy DataAnalyzer.
    analyzer = DataAnalyzer()

    # Vypocitame statistiky zo spojeneho datasetu.
    statistics = analyzer.summary(merged_data)

    # Vypiseme vyslednu tabulku.
    print("\nStatistiky jednotlivych velicin:")
    print(statistics.round(2))

    # 7. Korelacna analyza znecistujucich latok
    print("\n=== Korelacna analyza ===")

    # Vypocitame korelacnu maticu.
    correlation_matrix = analyzer.correlation(merged_data)

    # Vypiseme vysledky na tri desatinne miesta.
    print("\nKorelacna matica:")
    print(correlation_matrix.round(3))

    # Vypiseme korelacie s PM2.5.
    print("\nKorelacie s PM2.5:")
    print(correlation_matrix["pm25"].round(3))

    # 8. Vizualizacia historickych merani
    print("\n=== Vizualizacia dat ===")

    # Vytvorime objekt triedy Visualizer.
    visualizer = Visualizer()

    # Vytvorime graf za januar 2025.
    fig = visualizer.plot_history(
        merged_data,
        "2025-01-01",
        "2025-02-01"
    )
    # Ulozime graf do PNG.
    visualizer.save_graph(
        fig,
        "pm25_pm10_januar_2025.png"
    )

    # Zobrazime graf v samostatnom okne.
    plt.show()

    # Po zatvoreni okna uvolnime graf z pamate.
    plt.close(fig)


    # 9. Graf vsetkych styroch znecistujucich latok
    print("\n=== Graf vsetkych velicin ===")

    # Vytvorime graf za januar 2025.
    fig_all = visualizer.plot_all_pollutants(
        merged_data,
        "2025-01-01",
        "2025-02-01"
    )

    # Ulozime vysledny graf.
    visualizer.save_graph(
        fig_all,
        "vsetky_veliciny_januar_2025.png"
    )

    # Zobrazime graf.
    plt.show()

    # Uvolnime obrazok z pamate.
    plt.close(fig_all)


    # 10. Vizualizacia korelacnej matice
    print("\n=== Graf korelacnej matice ===")

    # Vytvorime graf z uz vypocitanej korelacnej matice.
    fig_corr = visualizer.plot_correlation(
        correlation_matrix
    )

    # Ulozime graf do PNG.
    visualizer.save_graph(
        fig_corr,
        "korelacna_matica_2021_2025.png"
    )

    # Zobrazime graf.
    plt.show()

    # Uvolnime graf z pamate.
    plt.close(fig_corr)



    # Pripravime objekty pre ML experimenty.
    feature_engineering = FeatureEngineering()
    evaluator = ModelEvaluator()

    # Pripravime priecinok na ulozenie vysledkov.
    os.makedirs("outputs/results", exist_ok=True)

    # Experiment so vstupnymi atributmi.
    print("\n=== Experiment A/B/C - vsetky modely ===")

    # Predikcne horizonty a varianty vstupov.
    horizons = [1, 6, 24]
    variants = ["A", "B", "C"]

    # Dostupne predikcne modely.
    model_classes = {
        "Linear Regression": LinearRegressionModel,
        "Decision Tree": DecisionTreeModel,
        "Random Forest": RandomForestModel
    }

    # Zoznam na ulozenie vysledkov experimentov.
    experiment_results = []

    # Prejdeme vsetky predikcne horizonty.
    for horizon in horizons:

        # Pripravime atributy a cielove hodnoty.
        features_h = feature_engineering.build(
            merged_data,
            horizon=horizon
        )

        # Modely sa ucia na 2021-2023 a porovnavaju na roku 2024. Tretia cast sa priradi do
        # _, lebo testovaci rok 2025 sa nepouziva na vyber konfiguracie.
        train_h, val_h, _ = feature_engineering.split_data(
            features_h
        )

        # Pripravime treningove a validacne data.
        X_train_h, y_train_h = feature_engineering.prepare_xy(
            train_h
        )

        X_val_h, y_val_h = feature_engineering.prepare_xy(
            val_h
        )

        # notna() oznaci validacne hodiny s aktualnou PM2.5. Rovnakou maskou cez loc
        # vyberieme X aj y, aby sa kazda konfiguracia hodnotila na rovnakych dvojiciach pre
        # svoj horizont.
        common_mask = X_val_h["pm25"].notna()

        X_val_common = X_val_h.loc[common_mask]
        y_val_common = y_val_h.loc[common_mask]

        # Porovname varianty A, B a C.
        for variant in variants:

            X_train_variant = feature_engineering.select_features(
                X_train_h,
                variant
            )

            X_val_variant = feature_engineering.select_features(
                X_val_common,
                variant
            )

            # Slovnik obsahuje triedy. Volanie model_class() vytvori novu instanciu pre
            # konkretnu kombinaciu.
            # Polymorfne volania train a predict umoznia pouzit rovnaky cyklus pre vsetky
            # algoritmy.
            for model_name, model_class in model_classes.items():

                model = model_class()
                model.train(X_train_variant, y_train_h)

                predictions = model.predict(X_val_variant)

                metrics = evaluator.evaluate(
                    y_val_common,
                    predictions
                )

                # Ulozime vysledky experimentu.
                experiment_results.append({
                    "horizon": horizon,
                    "variant": variant,
                    "model": model_name,
                    "MAE": metrics["MAE"],
                    "RMSE": metrics["RMSE"],
                    "R2": metrics["R2"]
                })

                print(
                    f"{horizon:2}h | {variant} | "
                    f"{model_name:17} | "
                    f"MAE={metrics['MAE']:.3f} | "
                    f"RMSE={metrics['RMSE']:.3f} | "
                    f"R2={metrics['R2']:.3f}"
                )

    # Vytvorime tabulku zo vsetkych experimentov.
    experiment_table = pd.DataFrame(experiment_results)

    # Ulozime vysledky experimentov.
    experiment_table.to_csv(
        "outputs/results/feature_experiments.csv",
        index=False
    )

    print("\nExperimenty boli uspesne ulozene.")

    # groupby rozdeli vysledky podla horizontu. idxmin vrati index riadka s najnizsou MAE v
    # kazdej skupine, pri zhode prvy.
    # loc vyberie cele konfiguracie. RMSE a R2 ostavaju doplnkovymi metrikami.
    print("\n=== Najlepsie modely podla MAE ===")

    best_indices = experiment_table.groupby(
        "horizon"
    )["MAE"].idxmin()

    best_models = experiment_table.loc[
        best_indices
    ].copy()

    best_models = best_models.sort_values(
        "horizon"
    )

    print(
        best_models.round(3).to_string(index=False)
    )

    # Ulozime najlepsie konfiguracie.
    best_models.to_csv(
        "outputs/results/best_models.csv",
        index=False
    )

    print("\nNajlepsie modely boli ulozene.")



# Spusti hlavnu funkciu iba pri priamom spusteni suboru.
if __name__ == "__main__":
    main()