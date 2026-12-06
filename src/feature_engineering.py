
import pandas as pd


class FeatureEngineering:
    """
    Trieda na pripravu vstupnych a cielovych
    premennych pre modely strojoveho ucenia.
    """

    def __init__(self):
        """Inicializacia objektu."""
        pass

    def build(
        self,
        data: pd.DataFrame,
        horizon: int = 1
    ) -> pd.DataFrame:
        """
        Pripravi vstupne atributy a cielovu hodnotu.

        horizon: Predikcny horizont v hodinach.
        """

        # Vytvorime kopiu povodnych dat.
        features = data.copy()

        # Vytvorime historicke hodnoty PM2.5.
        features["pm25_lag1"] = features["pm25"].shift(1)
        features["pm25_lag3"] = features["pm25"].shift(3)
        features["pm25_lag6"] = features["pm25"].shift(6)

        # Vytvorime casove atributy.
        features["hour"] = features["datetime"].dt.hour
        features["day_of_week"] = features["datetime"].dt.day_of_week
        features["month"] = features["datetime"].dt.month

        # Vytvorime buducu cielovu hodnotu PM2.5.
        features["target"] = features["pm25"].shift(-horizon)

        # Ulozime aj cas, pre ktory vytvarame predikciu.
        features["target_datetime"] = (
            features["datetime"] + pd.Timedelta(hours=horizon)
        )

        return features

    def split_data(
        self,
        features: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Rozdeli data chronologicky podla rokov.

        Train: 2021-2023
        Validation: 2024
        Test: 2025
        """

        # Hranice jednotlivych obdobi v UTC.
        train_end = pd.Timestamp("2024-01-01", tz="UTC")
        val_end = pd.Timestamp("2025-01-01", tz="UTC")
        test_end = pd.Timestamp("2026-01-01", tz="UTC")

        # Treningove zaznamy aj ich ciele
        # musia byt pred zaciatkom roku 2024.
        train = features[
            (features["datetime"] < train_end) &
            (features["target_datetime"] < train_end)
        ].copy()

        # Validacne zaznamy aj ich ciele
        # musia patrit do roku 2024.
        validation = features[
            (features["datetime"] >= train_end) &
            (features["datetime"] < val_end) &
            (features["target_datetime"] < val_end)
        ].copy()

        # Testovacie zaznamy aj ich ciele
        # musia patrit do roku 2025.
        test = features[
            (features["datetime"] >= val_end) &
            (features["datetime"] < test_end) &
            (features["target_datetime"] < test_end)
        ].copy()

        return train, validation, test


    def prepare_xy(
        self,
        data: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.Series]:
        """
        Pripravi vstupne atributy X a cielove hodnoty y.

        Odstrani riadky, v ktorych chyba cielova
        koncentracia PM2.5.
        """

        # Odstranime iba riadky s chybajucim cielom.
        prepared = data.dropna(subset=["target"]).copy()

        # Definujeme vstupne atributy modelu.
        input_columns = [
            "pm25",
            "pm10",
            "no2",
            "o3",
            "pm25_lag1",
            "pm25_lag3",
            "pm25_lag6",
            "hour",
            "day_of_week",
            "month"
        ]

        # Vyberieme vstupne premenne X.
        X = prepared[input_columns].copy()

        # Vyberieme cielovu premennu y.
        y = prepared["target"].copy()

        # Vratime vstupy a cielove hodnoty.
        return X, y


    def prepare_final_split(
        self,
        features: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Rozdeli data pre finalne trenovanie a testovanie.

        Trening: 2021-2024
        Test: 2025
        """

        # Casove hranice v UTC.
        test_start = pd.Timestamp("2025-01-01", tz="UTC")
        test_end = pd.Timestamp("2026-01-01", tz="UTC")

        # Treningove vstupy aj ich ciele musia byt
        # pred zaciatkom testovacieho roka.
        final_train = features[
            (features["datetime"] < test_start) &
            (features["target_datetime"] < test_start)
        ].copy()

        # Testovacie vstupy aj ich ciele
        # musia patrit do roku 2025.
        final_test = features[
            (features["datetime"] >= test_start) &
            (features["datetime"] < test_end) &
            (features["target_datetime"] < test_end)
        ].copy()

        return final_train, final_test


    def select_features(
        self,
        X: pd.DataFrame,
        variant: str
    ) -> pd.DataFrame:
        """
        Vyberie vstupne atributy podla variantu A, B alebo C.
        """

        # Zakladne vstupy - historia PM2.5 a cas.
        basic_features = [
            "pm25",
            "pm25_lag1",
            "pm25_lag3",
            "pm25_lag6",
            "hour",
            "day_of_week",
            "month"
        ]

        # Definujeme tri varianty vstupov.
        variants = {
            "A": basic_features,
            "B": basic_features + ["pm10"],
            "C": basic_features + ["pm10", "no2", "o3"]
        }

        # Skontrolujeme existenciu variantu.
        if variant not in variants:
            raise ValueError(
                f"Neznamy variant vstupov: {variant}"
            )

        # Vyberieme pozadovane stlpce.
        selected = X[variants[variant]].copy()

        return selected
