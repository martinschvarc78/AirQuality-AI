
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

    Poskytuje spolocne rozhranie pre Discord a lokalny testovaci skript. Kompoziciou drzi
    komponenty na analyzu, vyrobu atributov a grafy. Uchovava nacitanu hodinovu tabulku,
    modely a ich konfiguracie pod klucom horizontu. Vdaka oddeleniu od Discordu mozno
    operacie testovat priamo bez siete.
    """

    def __init__(self) -> None:
        """
        Inicializuje komponenty aplikacie.

        self je konkretna instancia. Kazda ma vlastne slovniky modelov a zacina s data=None,
        co metody pouzivaju ako signal, ze CSV este nebolo nacitane. Objekt DataAnalyzer sa
        vytvori, ale get_statistics pocita statistiky priamo.
        """

        # Kompozicia - objekty dalsich tried.
        self.analyzer = DataAnalyzer()
        self.feature_engineering = FeatureEngineering()
        self.visualizer = Visualizer()

        # Tu uchovavame nacitany dataset.
        self.data = None

        # Slovnik natrenovanych modelov.
        self.models = {}

        # Informacie o modeloch - nazov a variant vstupov.
        self.model_info = {}

    def load_data(self) -> None:
        """
        Nacita spracovane merania zo suboru CSV.

        Cesta je relativna k pracovnemu priecinku a smeruje na vystup
        DataProcessor.save_data. Pri chybajucom CSV vznikne FileNotFoundError. Uspesne
        volanie ulozi DataFrame do self.data a jeho casy normalizuje do UTC, aby ich bolo
        mozne porovnat s hranicami dotazov.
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
        Nacita natrenovane modely a ich konfiguracie.

        best_models.csv vytvoril main.py vyberom podla validacnej MAE. Riadok urcuje horizont
        v hodinach, variant stlpcov a nazov regresora. train.py z tejto konfiguracie vytvoril
        subory model_{horizon}h.joblib.

        Metoda naplna self.models a self.model_info po jednom horizonte. Chybajuci subor
        vyvola FileNotFoundError. Neznama konfiguracia, nesediaci typ alebo pocet vstupov
        vyvola ValueError. Ak chyba nastane uprostred cyklu, predtym nacitane polozky ostanu
        v slovnikoch.
        """

        # Nacitame konfiguracie vybrane validaciou.
        best_models = pd.read_csv(
            "outputs/results/best_models.csv"
        )

        # iterrows() poskytne index a riadok CSV ako Series. Index je tu nepouzity (_),
        # skutocny kluc slovnikov je horizon prevedeny na int.
        for _, configuration in best_models.iterrows():

            horizon = int(configuration["horizon"])
            variant = configuration["variant"]
            model_name = configuration["model"]

            # Zostavime cestu k modelu.
            model_path = Path(
                f"outputs/models/model_{horizon}h.joblib"
            )

            # Overime, ci model existuje.
            if not model_path.is_file():
                raise FileNotFoundError(
                    f"Model neexistuje: {model_path}"
                )


            # joblib.load obnovi ulozenu instanciu vratane Pipeline, medianov a nauceneho
            # regresora. Tento format pri nacitani moze vykonat kod, preto ma subor pochadzat
            # z doveryhodneho treningu.
            model = joblib.load(model_path)

            # Ocakavane typy modelov.
            model_types = {
                "Linear Regression": "LinearRegressionModel",
                "Decision Tree": "DecisionTreeModel",
                "Random Forest": "RandomForestModel"
            }

            # Pocet vstupnych atributov pre jednotlive varianty.
            feature_counts = {
                "A": 7,
                "B": 8,
                "C": 10
            }

            # Overime platnost konfiguracie.
            if model_name not in model_types or variant not in feature_counts:
                raise ValueError(
                    f"Neplatna konfiguracia modelu pre {horizon}h."
                )

            # Konfiguracia obsahuje zobrazovany nazov, model_types ho mapuje na nazov Python
            # triedy.
            # Porovnanie type(model).__name__ kontroluje zhodu nazvu konkretnej triedy s tym,
            # co bolo vybrane validaciou.
            if type(model).__name__ != model_types[model_name]:
                raise ValueError(
                    f"Nespravny typ modelu pre {horizon}h."
                )

            # Pipeline si z fit() pamata nazvy povodnych vstupnych stlpcov v
            # feature_names_in_. Tu sa cita iba ich pocet.
            # Presne nazvy a poradie pre dalsie volanie predict pripravi select_features.
            actual_count = len(model.model.feature_names_in_)

            if actual_count != feature_counts[variant]:
                raise ValueError(
                    f"Model pre {horizon}h nema spravny pocet vstupov."
                )

            # Ulozime skontrolovany model.
            self.models[horizon] = model


            # Ulozime informacie o modeli.
            self.model_info[horizon] = {
                "name": model_name,
                "variant": variant
            }

            print(
                f"Nacitany: {model_name}, "
                f"horizont {horizon}h, variant {variant}"
            )

    def get_latest_measurements(self) -> dict:
        """
        Vrati posledne dostupne merania
        pre PM2.5, PM10, NO2 a O3.

        Vracia slovnik pre styri latky, s casom a hodnotou alebo None pri chybajucich
        meraniach. Kazda latka sa filtruje samostatne, takze najnovsie platne casy sa mozu
        lisit.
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

            # idxmax() vrati oznacenie riadka s najvyssim casom. loc pouzije toto oznacenie
            # aj ked po dropna ostali medzery v indexe.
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

        pollutant vybera stlpec a start_date s end_date zadavaju zahrnuty rozsah dni vo
        formate YYYY-MM-DD. Vracia kopiu stlpca datetime a zvolenej koncentracie s dostupnymi
        meraniami. Nepripravene data, neznama latka a neplatny rozsah vyvolaju ValueError.
        """

        # Skontrolujeme nacitanie dat.
        if self.data is None:
            raise ValueError(
                "Data nie su nacitane."
            )

        # Povolene kody musia zodpovedat stlpcom spracovaneho datasetu.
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

        # Regularny vyraz overil tvar textu. strptime teraz odhali aj neexistujuci den alebo
        # mesiac a except poskytne vlastnu chybovu spravu.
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

        # Pridanim jedneho dna vznikne vylucna horna hranica. Maska >= start a <
        # end_exclusive tak zahrnie aj poslednu hodinu koncoveho dna.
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

        pollutant a datumy maju rovnaky vyznam ako v get_history. Pri prazdnom vysledku alebo
        intervale nad 31 kalendarnych dni vznikne ValueError. Vracia Matplotlib Figure, ktoru
        moze volajuci ulozit alebo poslat na Discord.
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

        Parametre sa validuju v get_history. Slovnik obsahuje pocet platnych hodnot, priemer,
        median, minimum, maximum a vyberovu smerodajnu odchylku. Pri jedinom merani je std
        NaN. Prazdne obdobie vyvola ValueError.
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

        horizon je kluc v slovniku nacitanych modelov, v beznom pouziti 1, 6 alebo 24.
        Vysledny slovnik nesie horizont, zdrojovy cas, cielovy cas a jednu predikovanu
        koncentraciu. Predpoved sa viaze na historicky dataset. Metoda vyvola ValueError, ak
        chyba dataset, model, platna PM2.5 alebo pripraveny vstupny riadok.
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

        # Filtrovanie sluzi iba na urcenie zdrojoveho casu. Pre vypocet lagov treba povodnu
        # hodinovu os, lebo odstranenie medzier by posunulo ich skutocny cas.
        valid_data = self.data.dropna(
            subset=["pm25"]
        )

        if valid_data.empty:
            raise ValueError(
                "Nie su dostupne platne merania PM2.5."
            )

        # Najdeme posledny dostupny cas merania.
        latest_time = valid_data["datetime"].max()

        # Pouzijeme rovnaky build ako pri trenovani. Vytvori lagy aj kalendarne atributy pre
        # celu tabulku. Pri samotnej predikcii buduci target nepotrebujeme.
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

        # Ziskame variant vstupov pouzity pri trenovani modelu.
        variant = self.model_info[horizon]["variant"]

        # X je tabulka s rovnakymi stlpcami a poradim ako pri trenovani. prepare_xy tu
        # nevolame, lebo by mohla odstranit riadok bez znameho ciela.
        # Pripadnu chybajucu historiu alebo koncentraciu inej latky spracuje imputer ulozeny
        # v Pipeline.
        X = self.feature_engineering.select_features(
            latest_features,
            variant
        )

        # Ziskame natrenovany model.
        model = self.models[horizon]

        # Model vracia pole s predikciou pre kazdy riadok X. Index [0] vyberie prvu hodnotu a
        # float ju prevedie na bezne cislo Pythonu pre dalsie pouzitie.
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


