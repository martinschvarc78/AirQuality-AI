
"""
AirQuality AI - finalne vyhodnotenie modelov.

Vyhodnoti ulozene modely na testovacom roku 2025
a porovna ich s Persistence Baseline.
"""

from pathlib import Path

import joblib
import pandas as pd

from src.feature_engineering import FeatureEngineering
from src.model_evaluator import ModelEvaluator
from src.models.baseline import PersistenceBaseline
from src.visualizer import Visualizer
import matplotlib.pyplot as plt


def main() -> None:
    """Vyhodnoti finalne modely na roku 2025.

    Pre kazdy horizont nacita model a jeho variant z vysledkov predchadzajucich faz. Rok 2025
    sluzi ako nezavisly test. Skript nic netrenuje a podla testu nemeni konfiguraciu. Ulozi
    graf a spolocny CSV s vysledkami modelov aj PersistenceBaseline.
    """

    print("=== Finalne vyhodnotenie - rok 2025 ===")

    # Nacitame spracovane merania.
    data = pd.read_csv(
        "data/processed/air_quality_2021_2025.csv"
    )

    # Prevedieme casove znacky na UTC.
    data["datetime"] = pd.to_datetime(
        data["datetime"],
        utc=True
    )

    # Nacitame konfiguracie vybrane validaciou.
    best_models = pd.read_csv(
        "outputs/results/best_models.csv"
    )

    # Vytvorime objekty na pripravu a vyhodnotenie.
    feature_engineering = FeatureEngineering()
    evaluator = ModelEvaluator()
    baseline = PersistenceBaseline()

    # Zoznam pre ulozenie vysledkov.
    results = []

    # Objekt na vytvaranie grafov.
    visualizer = Visualizer()

    # Postupne vyhodnotime kazdy vybrany model.
    for _, configuration in best_models.iterrows():

        horizon = int(configuration["horizon"])
        variant = configuration["variant"]
        model_name = configuration["model"]

        print(f"\n=== Horizont {horizon}h ===")

        # Nacitame uz natrenovany model.
        model_path = Path(
            f"outputs/models/model_{horizon}h.joblib"
        )

        model = joblib.load(model_path)

        # Vytvorime vstupy a buduce cielove hodnoty.
        features = feature_engineering.build(
            data,
            horizon=horizon
        )

        # Vyberieme testovacie obdobie 2025.
        _, test = feature_engineering.prepare_final_split(
            features
        )

        # Vytvorime testovacie X a y.
        X_test, y_test = feature_engineering.prepare_xy(
            test
        )

        # prepare_xy ponechalo riadky so znamym cielom. notna potom vyberie aj dostupnu
        # aktualnu PM2.5, ktoru pouziva baseline ako predikciu.
        # Pouzitim rovnakej masky na X a y sa oba modely porovnaju na totoznych hodinach.
        # v ktorych ma baseline dostupnu PM2.5.
        valid_mask = X_test["pm25"].notna()

        X_common = X_test.loc[valid_mask]
        y_common = y_test.loc[valid_mask]

        # Vyberieme vstupy pouzite pri trenovani.
        X_model = feature_engineering.select_features(
            X_common,
            variant
        )

        # Predikcie ulozeneho ML modelu.
        model_predictions = model.predict(X_model)



        # Vytvorime graf predikcii pre kazdy horizont.
        # Pri suvislej sade 168 hodin pokryje tyzden. Po filtroch sa graf riadi poctom
        # dostupnych vzoriek, ktore mozu mat medzery.

        # Vyberieme maximalne 168 hodin.
        count = min(168, len(y_common))

        # loc vyberie casy podla indexov riadkov X_common a iloc[:count] vezme prve pozicie
        # po tomto vybere.
        # Pouzivame target_datetime, pretoze predikujeme
        # koncentraciu v buducnosti.
        prediction_times = test.loc[
            X_common.index, "target_datetime"
        ].iloc[:count]

        # Vykreslime skutocne a predikovane hodnoty.
        fig = visualizer.plot_predictions(
            prediction_times,
            y_common.iloc[:count],
            model_predictions[:count],
            f"PM2.5 - predikcia o {horizon} hodin, januar 2025"
        )

        # Kazdy horizont ulozime do samostatneho suboru.
        visualizer.save_graph(
            fig,
            f"predikcia_{horizon}h_test_2025.png"
        )

        # Zobrazime vytvoreny graf.
        plt.show()

        # Po zatvoreni grafu uvolnime pamat.
        plt.close(fig)

        # Predikcie jednoducheho baseline.
        baseline_predictions = baseline.predict(
            X_common
        )

        # Vyhodnotime oba modely na rovnakych hodinach.
        for name, predictions in [
            ("Baseline", baseline_predictions),
            (model_name, model_predictions)
        ]:

            metrics = evaluator.evaluate(
                y_common,
                predictions
            )

            # Ulozime vysledky.
            results.append({
                "horizon": horizon,
                "model": name,
                "variant": "-" if name == "Baseline" else variant,
                "samples": len(y_common),
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "R2": metrics["R2"]
            })

            print(
                f"{name}: "
                f"MAE={metrics['MAE']:.3f}, "
                f"RMSE={metrics['RMSE']:.3f}, "
                f"R2={metrics['R2']:.3f}"
            )

    # Vytvorime spolocnu tabulku vysledkov.
    results_table = pd.DataFrame(results)

    print("\n=== Finalne testovacie vysledky ===")
    print(results_table.round(3).to_string(index=False))

    # Pripravime priecinok na ulozenie vysledkov.
    output_folder = Path("outputs/results")
    output_folder.mkdir(parents=True, exist_ok=True)

    # Ulozime vysledky do CSV.
    results_table.to_csv(
        output_folder / "test_results_2025.csv",
        index=False
    )

    print("\nFinalne vysledky boli ulozene.")


if __name__ == "__main__":
    main()
