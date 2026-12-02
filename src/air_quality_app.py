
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
from datetime import datetime
import re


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

    def get_latest_measurements(self) -> dict:
        """
        Vrati posledne dostupne merania
        pre PM2.5, PM10, NO2 a O3.
        """

        # Skontrolujeme, ci su data nacitane.
        if self.data is None:
            raise ValueError(
                "Data nie su nacitane. Najskor zavolaj load_data()."
            )

        # Zoznam znecistujucich latok.
        pollutants = ["pm25", "pm10", "no2", "o3"]

        # Slovnik s poslednymi meraniami.
        latest = {}

        # Pre kazdu latku najdeme posledne platne meranie.
        for pollutant in pollutants:

            # Vyberieme riadky s platnou hodnotou latky.
            valid_data = self.data.dropna(
                subset=[pollutant]
            )

            # Ak neexistuje ziadne platne meranie.
            if valid_data.empty:
                latest[pollutant] = None
                continue

            # Najdeme riadok s najnovsim datumom a casom.
            latest_row = valid_data.loc[
                valid_data["datetime"].idxmax()
            ]

            # Ulozime hodnotu a cas merania.
            latest[pollutant] = {
                "datetime": latest_row["datetime"],
                "value": float(latest_row[pollutant])
            }

        return latest



    def get_history(
        self,
        pollutant: str,
        start_date: str,
        end_date: str
    ) -> pd.DataFrame:
        """
        Vrati historicke merania vybranej latky
        v zadanom datume od-do.
        """

        # Skontrolujeme nacitanie dat.
        if self.data is None:
            raise ValueError(
                "Data nie su nacitane."
            )

        # Povolené znecistujuce latky.
        allowed_pollutants = [
            "pm25", "pm10", "no2", "o3"
        ]

        if pollutant not in allowed_pollutants:
            raise ValueError(
                f"Neznama latka: {pollutant}. "
                "Pouzi pm25, pm10, no2 alebo o3."
            )

        # Overime format YYYY-MM-DD.
        for date_text in [start_date, end_date]:
            if not re.fullmatch(
                r"\d{4}-\d{2}-\d{2}",
                date_text
            ):
                raise ValueError(
                    "Nespravny format datumu. "
                    "Pouzi YYYY-MM-DD."
                )

        # Overime platnost datumov.
        try:
            start = pd.Timestamp(
                datetime.strptime(
                    start_date, "%Y-%m-%d"
                ),
                tz="UTC"
            )

            end = pd.Timestamp(
                datetime.strptime(
                    end_date, "%Y-%m-%d"
                ),
                tz="UTC"
            )

        except ValueError:
            raise ValueError(
                "Neplatny datum. Skontroluj den a mesiac."
            )

        # Zaciatocny datum nesmie byt po koncovom.
        if start > end:
            raise ValueError(
                "Zaciatocny datum musi byt "
                "pred koncovym datumom."
            )

        # Zahrnieme cely posledny den.
        end_exclusive = end + pd.Timedelta(days=1)

        # Vyberieme zaznamy z pozadovaneho obdobia.
        history = self.data.loc[
            (self.data["datetime"] >= start) &
            (self.data["datetime"] < end_exclusive),
            ["datetime", pollutant]
        ].copy()

        # Odstranime chybajuce merania.
        history = history.dropna(
            subset=[pollutant]
        )

        return history




    def create_history_graph(
        self,
        pollutant: str,
        start_date: str,
        end_date: str
    ):
        """
        Vytvori graf historickych merani.

        Maximalny rozsah grafu je 31 dni.
        """

        # Ziskame historicke merania.
        # Metoda get_history uz kontroluje
        # platnost datumov aj nazov latky.
        history = self.get_history(
            pollutant,
            start_date,
            end_date
        )

        # Vypocitame pocet dni vratane koncoveho dna.
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)

        days = (end - start).days + 1

        # Obmedzime maximalny rozsah grafu.
        if days > 31:
            raise ValueError(
                "Graf moze zobrazovat maximalne 31 dni. "
                "Vyber kratsie obdobie."
            )

        # Skontrolujeme dostupnost merani.
        if history.empty:
            raise ValueError(
                "Pre zadane obdobie neexistuju platne merania."
            )

        # Vytvorime graf pomocou triedy Visualizer.
        fig = self.visualizer.plot_pollutant(
            history,
            pollutant
        )

        return fig


    def get_statistics(
        self,
        pollutant: str,
        start_date: str,
        end_date: str
    ) -> dict:
        """
        Vypocita zakladne statistiky vybranej latky
        za pozadovane obdobie.
        """

        # Ziskame historicke merania vybranej latky.
        history = self.get_history(
            pollutant,
            start_date,
            end_date
        )

        # Skontrolujeme, ci existuju platne merania.
        if history.empty:
            raise ValueError(
                "Pre zadane obdobie neexistuju platne merania."
            )

        # Vyberieme ciselne hodnoty koncentracie.
        values = history[pollutant]

        # Vypocitame zakladne statistiky.
        statistics = {
            "pollutant": pollutant,
            "count": int(values.count()),
            "mean": float(values.mean()),
            "median": float(values.median()),
            "min": float(values.min()),
            "max": float(values.max()),
            "std": float(values.std())
        }

        return statistics


    def predict_pm25(self, horizon: int) -> dict:
        """
        Predpovie koncentraciu PM2.5 o 1, 6 alebo 24 hodin
        od posledneho platneho historickeho merania.
        """

        # Skontrolujeme, ci su data nacitane.
        if self.data is None:
            raise ValueError(
                "Data nie su nacitane. Zavolaj load_data()."
            )

        # Skontrolujeme dostupnost modelu.
        if horizon not in self.models:
            raise ValueError(
                f"Model pre horizont {horizon}h nie je dostupny."
            )

        # Vyberieme merania s platnou aktualnou PM2.5.
        valid_data = self.data.dropna(
            subset=["pm25"]
        )

        if valid_data.empty:
            raise ValueError(
                "Nie su dostupne platne merania PM2.5."
            )

        # Najdeme posledny dostupny cas merania.
        latest_time = valid_data["datetime"].max()

        # Vytvorime vstupne atributy pre zvoleny horizont.
        features = self.feature_engineering.build(
            self.data,
            horizon=horizon
        )

        # Vyberieme iba riadok posledneho merania.
        # Nepotrebujeme znamu cielovu hodnotu z buducnosti.
        latest_features = features.loc[
            features["datetime"] == latest_time
        ].copy()

        if latest_features.empty:
            raise ValueError(
                "Nepodarilo sa pripravit vstupy predikcie."
            )

        # Pouzijeme variant C s desiatimi atributmi.
        X = self.feature_engineering.select_features(
            latest_features,
            "C"
        )

        # Ziskame natrenovany model.
        model = self.models[horizon]

        # Vypocitame predikciu.
        prediction = float(model.predict(X)[0])

        # Vypocitame cas, pre ktory plati predikcia.
        target_time = latest_time + pd.Timedelta(
            hours=horizon
        )

        # Vratime vysledok spolu s casovymi udajmi.
        return {
            "horizon": horizon,
            "source_datetime": latest_time,
            "target_datetime": target_time,
            "prediction": prediction
        }


