
"""
AirQuality AI - analyza vstupnych atributov.

Vypocet vzajomnej informacie pre predikciu
PM2.5 pri horizonte 1, 6 a 24 hodin.
"""

from pathlib import Path

import pandas as pd

from src.data_analyzer import DataAnalyzer
from src.feature_engineering import FeatureEngineering
from src.visualizer import Visualizer
import matplotlib.pyplot as plt


def main() -> None:
    """Vypocita Mutual Information na treningovych datach.

    Pre horizonty 1, 6 a 24 h odhadne Mutual Information pre vsetkych desat atributov.
    Pouzije iba treningove roky 2021-2023. Vytvori samostatne CSV aj spolocny graf. Skore sa
    pouziva na analyzu a tu nijako nemeni definiciu variantov A/B/C.
    """

    print("=== Mutual Information - AirQuality AI ===")

    # Nacitame uz spracovany dataset.
    data = pd.read_csv(
        "data/processed/air_quality_2021_2025.csv"
    )

    # Prevedieme casove znacky do UTC.
    data["datetime"] = pd.to_datetime(
        data["datetime"],
        utc=True
    )

    # Vytvorime objekty nasich OOP tried.
    analyzer = DataAnalyzer()
    feature_engineering = FeatureEngineering()

    # Priecinok pre vystupne vysledky.
    output_folder = Path("outputs/results")
    output_folder.mkdir(parents=True, exist_ok=True)

    # Objekt na tvorbu grafov.
    visualizer = Visualizer()

    # Slovnik s MI pre jednotlive horizonty.
    all_mi_scores = {}

    # Preskumame vsetky predikcne horizonty.
    for horizon in [1, 6, 24]:

        print(f"\n=== Horizont {horizon}h ===")

        # Pripravime vstupy a buduce cielove hodnoty.
        features = feature_engineering.build(
            data,
            horizon=horizon
        )

        # Pouzijeme iba povodnu treningovu mnozinu
        # z rokov 2021-2023.
        train, _, _ = feature_engineering.split_data(
            features
        )

        # Vytvorime vstupnu tabulku X a ciel y.
        X_train, y_train = feature_engineering.prepare_xy(
            train
        )

        # Vypocitame MI vsetkych vstupnych atributov.
        mi_scores = analyzer.mutual_information(
            X_train,
            y_train
        )

        # Ulozime skore pre spolocny graf.
        all_mi_scores[f"{horizon}h"] = mi_scores

        # Vypiseme vysledky.
        print(mi_scores.round(4).to_string())

        # Ulozime vysledky do CSV.
        mi_scores.to_csv(
            output_folder / f"mutual_information_{horizon}h.csv",
            header=True
        )

    # Kazdy zaznam slovnika je Series s nazvami atributov v indexe. DataFrame ich zarovna
    # podla tychto nazvov, aj ked sa poradie zo sort_values pre jednotlive horizonty lisi.
    mi_table = pd.DataFrame(all_mi_scores)

    # Vytvorime porovnavaci graf.
    fig = visualizer.plot_mutual_information(
        mi_table
    )

    # Ulozime graf.
    visualizer.save_graph(
        fig,
        "mutual_information_comparison.png"
    )

    # Zobrazime graf.
    plt.show()

    # Uvolnime pamat.
    plt.close(fig)


    print("\nVysledky Mutual Information boli ulozene.")



if __name__ == "__main__":
    main()
