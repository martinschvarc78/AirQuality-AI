
"""
AirQuality AI - hlavna aplikacna trieda.

Spaja nacitavanie dat, analyzu, vizualizaciu
a predikcne modely.
"""

from pathlib import Path

import joblib
import pandas as pd

from src.data_analyzer import DataAnalyzer
from src.feature_engineering import FeatureEngineering
from src.visualizer import Visualizer


class AirQualityApp:
    """
    Hlavna trieda aplikacie AirQuality AI.
    """

    def __init__(self) -> None:
        """
        Inicializuje komponenty aplikacie.
        """

        # Kompozicia - objekty dalsich tried.
        self.analyzer = DataAnalyzer()
        self.feature_engineering = FeatureEngineering()
        self.visualizer = Visualizer()

        # Tu uchovavame nacitany dataset.
        self.data = None

        # Slovnik natrenovanych modelov.
        self.models = {}

    def load_data(self) -> None:
        """
        Nacita spracovane merania zo suboru CSV.
        """

        file_path = Path(
            "data/processed/air_quality_2021_2025.csv"
        )

        # Skontrolujeme, ci subor existuje.
        if not file_path.is_file():
            raise FileNotFoundError(
                f"Dataset neexistuje: {file_path}"
            )

        # Nacitame CSV.
        self.data = pd.read_csv(file_path)

        # Prevedieme casove znacky do UTC.
        self.data["datetime"] = pd.to_datetime(
            self.data["datetime"],
            utc=True
        )

        print("Data boli uspesne nacitane.")

    def load_models(self) -> None:
        """
        Nacita natrenovane modely pre 1, 6 a 24 hodin.
        """

        for horizon in [1, 6, 24]:

            # Cesta k natrenovanemu modelu.
            model_path = Path(
                f"outputs/models/model_{horizon}h.joblib"
            )

            # Skontrolujeme existenciu modelu.
            if not model_path.is_file():
                raise FileNotFoundError(
                    f"Model neexistuje: {model_path}"
                )

            # Nacitame model do slovnika.
            self.models[horizon] = joblib.load(
                model_path
            )

            print(f"Model {horizon}h bol nacitany.")
