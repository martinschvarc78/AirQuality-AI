
import pandas as pd
from sklearn.feature_selection import mutual_info_regression


class DataAnalyzer:
    """
    Trieda na statisticku analyzu kvality ovzdusia.
    """

    def __init__(self):
        """
        Inicializacia objektu DataAnalyzer.
        """
        pass

    def summary(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Vypocita zakladne statistiky znecistujucich latok.

        Vracia tabulku so statistickymi ukazovatelmi.
        """

        # Zoznam velicin, ktore chceme analyzovat.
        pollutants = ["pm25", "pm10", "no2", "o3"]

        # Vyberieme iba stlpce s koncentraciami.
        values = data[pollutants]

        # Vypocitame zakladne statistiky.
        statistics = values.agg(
            ["count", "mean", "median", "min", "max", "std", "var"]
        )

        # Otocime tabulku pre lepsiu citatelnost.
        statistics = statistics.T

        # Vratime tabulku s vysledkami.
        return statistics

    def correlation(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Vypocita Pearsonovu korelacnu maticu
        medzi jednotlivymi znecistujucimi latkami.

        Vracia tabulku korelacnych koeficientov.
        """

        # Zoznam analyzovanych velicin.
        pollutants = ["pm25", "pm10", "no2", "o3"]

        # Vyberieme iba stlpce s koncentraciami.
        values = data[pollutants]

        # Vypocitame Pearsonovu korelacnu maticu.
        correlation_matrix = values.corr(method="pearson")

        # Vratime vyslednu tabulku.
        return correlation_matrix

    def mutual_information(
        self,
        X: pd.DataFrame,
        y: pd.Series
    ) -> pd.Series:
        """
        Vypocita vzajomnu informaciu medzi vstupnymi
        atributmi a buducou koncentraciou PM2.5.
        """

        # Vytvorime kopiu vstupov.
        X_clean = X.copy()

        # Chybajuce hodnoty nahradime medianmi
        # vypocitanymi iba z tychto treningovych dat.
        X_clean = X_clean.fillna(X_clean.median())

        # Odhadneme vzajomnu informaciu.
        mi_values = mutual_info_regression(
            X_clean,
            y,
            random_state=42,
            discrete_features=False
        )

        # Vytvorime prehlad vysledkov.
        mi_scores = pd.Series(
            mi_values,
            index=X.columns,
            name="mutual_information"
        )

        # Zoradime atributy od najvyssieho MI.
        mi_scores = mi_scores.sort_values(
            ascending=False
        )

        return mi_scores

