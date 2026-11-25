
"""
Hlavny vstupny bod pre konzolove spustenie AirQuality AI.

V tejto faze kontroluje prostredie a testuje
nacitavanie historickych merani CHMU.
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
from src.models.baseline import PersistenceBaseline
from src.model_evaluator import ModelEvaluator
from src.models.linear_regression import LinearRegressionModel
from src.models.decision_tree import DecisionTreeModel
from src.models.random_forest import RandomForestModel


def check_environment() -> None:
    """
    Nacita premenne prostredia a vypise
    zakladne informacie o knizniciach.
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


def test_data_loader() -> None:
    """Otestuje nacitanie historickych merani."""

    loader = DataLoader()
    data = loader.load_zip(2025, 40288)

    print("\nPrvych 5 merani:")
    print(data.head())

    print("\nRozmery datasetu:")
    print(data.shape)

    print("\nNazvy stlpcov:")
    print(data.columns.tolist())

    print("\nPocet zaznamov podla ID_VALUE_TYPE:")
    print(data["ID_VALUE_TYPE"].value_counts())

    # NOVA CAST - kontrola platnych merani

    valid_data = data[data["ID_VALUE_TYPE"] == 9].copy()

    print("\nPocet platnych merani:")
    print(len(valid_data))

    invalid_count = len(data) - len(valid_data)

    print("\nPocet neplatnych merani:")
    print(invalid_count)

    print("\nStatistiky PM2.5:")
    print(valid_data["VALUE"].describe())

def main() -> None:
    """
    Hlavna funkcia aplikacie.
    """

    # Skontrolujeme prostredie.
    check_environment()

    # Otestujeme nacitanie historickych dat.
    test_data_loader()

    # Nacitame vsetky dostupne historicke data
    print("\n=== Nacitanie vsetkych velicin ===")

    loader = DataLoader()
    datasets = loader.load_all()

    print(f"\nPocet nacitanych datasetov: {len(datasets)}")

    # 4. Kontrola kvality vsetkych datasetov
    print("\n=== Kontrola kvality dat ===")

    for (year, pollutant), data in datasets.items():
        # Celkovy pocet zaznamov
        total = len(data)

        # Pocet verifikovanych merani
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

    # 5. Test spracovania dat PM2.5
    print("\n=== Test DataProcessor ===")

    # Vytvorime objekt triedy DataProcessor.
    processor = DataProcessor()

    # Zoberieme povodne merania PM2.5 za rok 2025.
    original_data = datasets[(2025, "pm25")]

    # Vycistime ich.
    cleaned_data = processor.clean(original_data)

    # Vypiseme prvych 5 riadkov.
    print("\nPrvych 5 vycistenych merani:")
    print(cleaned_data.head())

    # Spocitame chybajuce koncentracie.
    print("\nPocet chybajucich hodnot:")
    print(cleaned_data["VALUE"].isna().sum())

    # Skontrolujeme pocet riadkov.
    print("\nPocet riadkov po cisteni:")
    print(len(cleaned_data))

    # Skontrolujeme duplicitne casove znacky.
    duplicate_count = processor.check_duplicates(cleaned_data)

    print("\nPocet duplicitnych casov:")
    print(duplicate_count)

    # Spojime vsetky styri veliciny.
    print("\n=== Spojenie merani ===")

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

    # Overime, ci medzi zaznamami nie su casove medzery.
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


    # 11. Priprava vstupnych a cielovych premennych
    print("\n=== Feature Engineering ===")

    # Vytvorime objekt triedy FeatureEngineering.
    feature_engineering = FeatureEngineering()

    # Pripravime data pre predikciu o 1 hodinu.
    features = feature_engineering.build(
        merged_data,
        horizon=1
    )

    # Vypiseme prvych 10 riadkov vybranych stlpcov.
    print(
        features[
            ["datetime", "pm25", "pm25_lag1",
             "pm25_lag3", "pm25_lag6", "target"]
        ].head(10)
    )

    # Vypiseme rozmery vyslednej tabulky.
    print("\nRozmery tabulky:")
    print(features.shape)


    # 12. Chronologicke rozdelenie dat
    print("\n=== Rozdelenie dat ===")

    train, validation, test = feature_engineering.split_data(
        features
    )

    # Vypiseme pocet zaznamov.
    print(f"Train: {len(train)}")
    print(f"Validation: {len(validation)}")
    print(f"Test: {len(test)}")

    # Skontrolujeme casove hranice.
    print("\nCasove rozsahy:")

    for name, dataset in [
        ("Train", train),
        ("Validation", validation),
        ("Test", test)
    ]:
        print(
            f"{name}: "
            f"{dataset['datetime'].min()} - "
            f"{dataset['datetime'].max()}"
        )


    # 13. Priprava vstupov a cielov pre ML
    print("\n=== Priprava X a y ===")

    # Pripravime treningove data.
    X_train, y_train = feature_engineering.prepare_xy(train)

    # Pripravime validacne data.
    X_val, y_val = feature_engineering.prepare_xy(validation)

    # Pripravime testovacie data.
    X_test, y_test = feature_engineering.prepare_xy(test)

    # Vypiseme rozmery vstupnych tabuliek.
    print(f"X_train: {X_train.shape}")
    print(f"X_val:   {X_val.shape}")
    print(f"X_test:  {X_test.shape}")

    # Vypiseme pocty cielovych hodnot.
    print(f"y_train: {y_train.shape}")
    print(f"y_val:   {y_val.shape}")
    print(f"y_test:  {y_test.shape}")

    # Skontrolujeme chybajuce vstupne hodnoty.
    print("\nChybajuce vstupne hodnoty v treningu:")
    print(X_train.isna().sum())

    # Overime, ze cielove hodnoty neobsahuju NaN.
    print("\nChybajuce cielove hodnoty:")
    print(y_train.isna().sum())
    print(y_val.isna().sum())
    print(y_test.isna().sum())


    # 14. Prvy referencny predikcny model
    print("\n=== Persistence Baseline ===")

    # Vytvorime objekt baseline modelu.
    baseline = PersistenceBaseline()

    # Vyberieme iba validacne riadky,
    # kde pozname aktualnu koncentraciu PM2.5.
    valid_mask = X_val["pm25"].notna()

    X_val_baseline = X_val.loc[valid_mask]
    y_val_baseline = y_val.loc[valid_mask]

    # Vytvorime predikcie.
    predictions = baseline.predict(X_val_baseline)

    # Zobrazime prvych 10 predikcii.
    print("\nPrvych 10 predikcii:")

    for actual, predicted in zip(
        y_val_baseline.iloc[:10],
        predictions[:10]
    ):
        print(
            f"Skutocna: {actual:.1f} | "
            f"Predikcia: {predicted:.1f}"
        )


    # 15. Vyhodnotenie baseline modelu
    print("\n=== Vyhodnotenie Persistence Baseline ===")

    # Vytvorime objekt triedy ModelEvaluator.
    evaluator = ModelEvaluator()

    # Porovname skutocne a predikovane hodnoty.
    results = evaluator.evaluate(
        y_val_baseline,
        predictions
    )

    # Vypiseme jednotlive metriky.
    print(f"MAE:  {results['MAE']:.3f} µg/m³")
    print(f"RMSE: {results['RMSE']:.3f} µg/m³")
    print(f"R2:   {results['R2']:.3f}")


    # 16. Trenovanie linearnej regresie
    print("\n=== Linear Regression ===")

    # Vytvorime objekt regresneho modelu.
    linear_model = LinearRegressionModel()

    # Natrenujeme ho iba na rokoch 2021-2023.
    linear_model.train(X_train, y_train)

    # Vytvorime predikcie na validacnych datach 2024.
    # Pouzijeme rovnake casove body ako baseline.
    linear_predictions = linear_model.predict(
        X_val_baseline
    )

    # Vyhodnotime predikcie.
    linear_results = evaluator.evaluate(
        y_val_baseline,
        linear_predictions
    )

    # Vypiseme vysledky.
    print(f"MAE:  {linear_results['MAE']:.3f} µg/m³")
    print(f"RMSE: {linear_results['RMSE']:.3f} µg/m³")
    print(f"R2:   {linear_results['R2']:.3f}")


    # 17. Trenovanie rozhodovacieho stromu
    print("\n=== Decision Tree Regressor ===")

    # Vytvorime objekt rozhodovacieho stromu.
    tree_model = DecisionTreeModel()

    # Natrenujeme strom na rokoch 2021-2023.
    tree_model.train(X_train, y_train)

    # Vytvorime predikcie pre validacny rok 2024.
    # Pouzijeme rovnake casove body ako ostatne modely.
    tree_predictions = tree_model.predict(
        X_val_baseline
    )

    # Vyhodnotime presnost rozhodovacieho stromu.
    tree_results = evaluator.evaluate(
        y_val_baseline,
        tree_predictions
    )

    # Vypiseme vysledne metriky.
    print(f"MAE:  {tree_results['MAE']:.3f} µg/m³")
    print(f"RMSE: {tree_results['RMSE']:.3f} µg/m³")
    print(f"R2:   {tree_results['R2']:.3f}")


    # 18. Trenovanie Random Forest modelu
    print("\n=== Random Forest Regressor ===")

    # Vytvorime objekt modelu Random Forest.
    forest_model = RandomForestModel()

    # Natrenujeme model iba na rokoch 2021-2023.
    forest_model.train(X_train, y_train)

    # Vytvorime predikcie na validacnom roku 2024.
    # Pouzijeme rovnake casove body ako ostatne modely.
    forest_predictions = forest_model.predict(
        X_val_baseline
    )

    # Vyhodnotime presnost modelu.
    forest_results = evaluator.evaluate(
        y_val_baseline,
        forest_predictions
    )

    # Vypiseme vysledky.
    print(f"MAE:  {forest_results['MAE']:.3f} µg/m³")
    print(f"RMSE: {forest_results['RMSE']:.3f} µg/m³")
    print(f"R2:   {forest_results['R2']:.3f}")


    # 19. Priprava dat pre predikciu o 6 hodin
    print("\n=== Predikcia PM2.5 o 6 hodin ===")

    # Vytvorime nove vstupy a ciele.
    features_6h = feature_engineering.build(
        merged_data,
        horizon=6
    )

    # Rozdelime data chronologicky.
    train_6h, val_6h, test_6h = (
        feature_engineering.split_data(features_6h)
    )

    # Pripravime X a y pre jednotlive mnoziny.
    X_train_6h, y_train_6h = (
        feature_engineering.prepare_xy(train_6h)
    )

    X_val_6h, y_val_6h = (
        feature_engineering.prepare_xy(val_6h)
    )

    # Vypiseme rozmery pripravenych dat.
    print(f"Train: {X_train_6h.shape}")
    print(f"Validation: {X_val_6h.shape}")

    # Skontrolujeme prve cielove hodnoty.
    print("\nPrvych 5 cielovych hodnot pre 6h:")
    print(y_val_6h.head())


    # 20. Trenovanie modelov pre predikciu o 6 hodin
    print("\n=== Porovnanie modelov - horizont 6h ===")

    # Vyberieme len validacne hodiny s platnou
    # aktualnou koncentraciou PM2.5.
    valid_mask_6h = X_val_6h["pm25"].notna()

    X_val_common_6h = X_val_6h.loc[valid_mask_6h]
    y_val_common_6h = y_val_6h.loc[valid_mask_6h]

    # Vytvorime slovnik jednotlivych modelov.
    models_6h = {
        "Baseline": PersistenceBaseline(),
        "Linear Regression": LinearRegressionModel(),
        "Decision Tree": DecisionTreeModel(),
        "Random Forest": RandomForestModel()
    }

    # Slovnik na ulozenie vysledkov.
    results_6h = {}

    # Postupne vyhodnotime vsetky modely.
    for name, model in models_6h.items():

        # Baseline nepotrebuje trenovanie.
        if name != "Baseline":
            model.train(X_train_6h, y_train_6h)

        # Vytvorime predikcie na rovnakych hodinach.
        predictions_6h = model.predict(X_val_common_6h)

        # Vypocitame metriky.
        metrics_6h = evaluator.evaluate(
            y_val_common_6h,
            predictions_6h
        )

        # Ulozime vysledky.
        results_6h[name] = metrics_6h

        # Vypiseme vysledky modelu.
        print(
            f"{name}: "
            f"MAE={metrics_6h['MAE']:.3f}, "
            f"RMSE={metrics_6h['RMSE']:.3f}, "
            f"R2={metrics_6h['R2']:.3f}"
        )


    # 21. Predikcia PM2.5 o 24 hodin
    print("\n=== Porovnanie modelov - horizont 24h ===")

    # Pripravime atributy a ciele pre horizont 24 hodin.
    features_24h = feature_engineering.build(
        merged_data,
        horizon=24
    )

    # Rozdelime data podla rokov.
    train_24h, val_24h, test_24h = (
        feature_engineering.split_data(features_24h)
    )

    # Pripravime treningove vstupy a ciele.
    X_train_24h, y_train_24h = (
        feature_engineering.prepare_xy(train_24h)
    )

    # Pripravime validacne vstupy a ciele.
    X_val_24h, y_val_24h = (
        feature_engineering.prepare_xy(val_24h)
    )

    # Vyberieme iba hodiny s platnou aktualnou PM2.5.
    valid_mask_24h = X_val_24h["pm25"].notna()

    X_val_common_24h = X_val_24h.loc[valid_mask_24h]
    y_val_common_24h = y_val_24h.loc[valid_mask_24h]

    # Vytvorime nove instancie vsetkych modelov.
    models_24h = {
        "Baseline": PersistenceBaseline(),
        "Linear Regression": LinearRegressionModel(),
        "Decision Tree": DecisionTreeModel(),
        "Random Forest": RandomForestModel()
    }

    # Slovnik na ulozenie vysledkov.
    results_24h = {}

    # Natrenujeme a vyhodnotime jednotlive modely.
    for name, model in models_24h.items():

        # Trenujeme iba ML modely, nie baseline.
        if name != "Baseline":
            model.train(X_train_24h, y_train_24h)

        # Predikujeme na rovnakych validacnych hodinach.
        predictions_24h = model.predict(
            X_val_common_24h
        )

        # Vypocitame presnost.
        metrics_24h = evaluator.evaluate(
            y_val_common_24h,
            predictions_24h
        )

        # Ulozime vysledky do slovnika.
        results_24h[name] = metrics_24h

        # Vypiseme vysledky.
        print(
            f"{name}: "
            f"MAE={metrics_24h['MAE']:.3f}, "
            f"RMSE={metrics_24h['RMSE']:.3f}, "
            f"R2={metrics_24h['R2']:.3f}"
        )


    # 22. Spolocna tabulka vysledkov modelov
    print("\n=== Porovnanie vsetkych modelov ===")

    # Vysledky pre predikciu o 1 hodinu.
    results_1h = {
        "Baseline": results,
        "Linear Regression": linear_results,
        "Decision Tree": tree_results,
        "Random Forest": forest_results
    }

    # Spojime vysledky vsetkych horizontov.
    all_results = {
        1: results_1h,
        6: results_6h,
        24: results_24h
    }

    # Zoznam pre jednotlive riadky tabulky.
    rows = []

    # Prejdeme vsetky predikcne horizonty.
    for horizon, models in all_results.items():

        # Prejdeme modely a ich metriky.
        for model_name, metrics in models.items():

            # Vytvorime jeden riadok vysledkov.
            rows.append({
                "horizon": horizon,
                "model": model_name,
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "R2": metrics["R2"]
            })

    # Vytvorime pandas DataFrame.
    results_table = pd.DataFrame(rows)

    # Vypiseme zaokruhlene vysledky.
    print(results_table.round(3).to_string(index=False))

    # Vytvorime priecinok pre vysledky.
    from pathlib import Path

    output_folder = Path("outputs/results")
    output_folder.mkdir(parents=True, exist_ok=True)

    # Ulozime vysledky do CSV.
    results_table.to_csv(
        output_folder / "validation_results.csv",
        index=False
    )

    print("\nVysledky boli ulozene.")


    # 23. Porovnanie vstupnych atributov
    print("\n=== Porovnanie variantov A, B, C ===")

    # Pouzijeme rovnake validacne hodiny ako pri baseline.
    # Vsetky varianty tak porovnavame na rovnakych vzorkach.

    for variant in ["A", "B", "C"]:

        # Vyberieme atributy pre trening.
        X_train_variant = feature_engineering.select_features(
            X_train,
            variant
        )

        # Vyberieme atributy pre validaciu.
        X_val_variant = feature_engineering.select_features(
            X_val_baseline,
            variant
        )

        # Vytvorime novy model linearnej regresie.
        model = LinearRegressionModel()

        # Natrenujeme model iba na rokoch 2021-2023.
        model.train(X_train_variant, y_train)

        # Vytvorime predikcie pre rok 2024.
        predictions_variant = model.predict(X_val_variant)

        # Vyhodnotime presnost predikcii.
        metrics = evaluator.evaluate(
            y_val_baseline,
            predictions_variant
        )

        # Vypiseme vysledky.
        print(
            f"Variant {variant} | "
            f"Pocet atributov: {X_train_variant.shape[1]} | "
            f"MAE: {metrics['MAE']:.3f} | "
            f"RMSE: {metrics['RMSE']:.3f} | "
            f"R2: {metrics['R2']:.3f}"
        )


    # 24. Experiment so vstupnymi atributmi
    print("\n=== Experiment A/B/C - vsetky modely ===")

    # Predikcne horizonty, ktore chceme testovat.
    horizons = [1, 6, 24]

    # Varianty vstupnych atributov.
    variants = ["A", "B", "C"]

    # Slovnik tried predikcnych modelov.
    model_classes = {
        "Linear Regression": LinearRegressionModel,
        "Decision Tree": DecisionTreeModel,
        "Random Forest": RandomForestModel
    }

    # Zoznam na ulozenie vysledkov experimentov.
    experiment_results = []

    # Prejdeme jednotlive predikcne horizonty.
    for horizon in horizons:

        # Pripravime atributy a cielove hodnoty.
        features_h = feature_engineering.build(
            merged_data,
            horizon=horizon
        )

        # Chronologicky rozdelime data.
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

        # Vyberieme spolocne validacne hodiny.
        common_mask = X_val_h["pm25"].notna()

        X_val_common = X_val_h.loc[common_mask]
        y_val_common = y_val_h.loc[common_mask]

        # Prejdeme varianty A, B a C.
        for variant in variants:

            # Vyberieme pozadovane treningove atributy.
            X_train_variant = feature_engineering.select_features(
                X_train_h,
                variant
            )

            # Vyberieme rovnake atributy pre validaciu.
            X_val_variant = feature_engineering.select_features(
                X_val_common,
                variant
            )

            # Prejdeme vsetky tri modely.
            for model_name, model_class in model_classes.items():

                # Vytvorime novy objekt modelu.
                model = model_class()

                # Natrenujeme model na treningovych datach.
                model.train(X_train_variant, y_train_h)

                # Vytvorime predikcie.
                predictions = model.predict(X_val_variant)

                # Vypocitame metriky.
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

                # Vypiseme aktualny vysledok.
                print(
                    f"{horizon:2}h | {variant} | "
                    f"{model_name:17} | "
                    f"MAE={metrics['MAE']:.3f} | "
                    f"RMSE={metrics['RMSE']:.3f} | "
                    f"R2={metrics['R2']:.3f}"
                )

    # Vytvorime tabulku zo vsetkych vysledkov.
    experiment_table = pd.DataFrame(experiment_results)

    # Ulozime vysledky do CSV.
    experiment_table.to_csv(
        "outputs/results/feature_experiments.csv",
        index=False
    )

    print("\nExperimenty boli uspesne ulozene.")


    # 25. Automaticky vyber najlepsie modely
    print("\n=== Najlepsie modely podla MAE ===")

    # Pre kazdy horizont najdeme riadok
    # s najnizsou priemernou absolutnou chybou.
    best_indices = experiment_table.groupby(
        "horizon"
    )["MAE"].idxmin()

    # Vyberieme najlepsie konfiguracie.
    best_models = experiment_table.loc[
        best_indices
    ].copy()

    # Zoradime vysledky podla horizontu.
    best_models = best_models.sort_values(
        "horizon"
    )

    # Vypiseme najlepsie konfiguracie.
    print(
        best_models.round(3).to_string(index=False)
    )

    # Ulozime vysledky do CSV.
    best_models.to_csv(
        "outputs/results/best_models.csv",
        index=False
    )

    print("\nNajlepsie modely boli ulozene.")


    # 26. Priprava finalneho treningu a testovania
    print("\n=== Finalne rozdelenie dat ===")

    # Zatial otestujeme horizont 1 hodina.
    features_final = feature_engineering.build(
        merged_data,
        horizon=1
    )

    # Rozdelime data na finalny trening a test.
    final_train, final_test = (
        feature_engineering.prepare_final_split(
            features_final
        )
    )

    # Pripravime vstupne a cielove hodnoty.
    X_final_train, y_final_train = (
        feature_engineering.prepare_xy(final_train)
    )

    X_final_test, y_final_test = (
        feature_engineering.prepare_xy(final_test)
    )

    # Vypiseme rozmery.
    print(f"Final train X: {X_final_train.shape}")
    print(f"Final train y: {y_final_train.shape}")

    print(f"Final test X:  {X_final_test.shape}")
    print(f"Final test y:  {y_final_test.shape}")

    # Skontrolujeme casove hranice.
    print("\nCasove rozsahy:")

    print(
        f"Train: {final_train['datetime'].min()} - "
        f"{final_train['datetime'].max()}"
    )

    print(
        f"Test: {final_test['datetime'].min()} - "
        f"{final_test['datetime'].max()}"
    )


# Spusti hlavnu funkciu iba pri priamom spusteni suboru.
if __name__ == "__main__":
    main()
