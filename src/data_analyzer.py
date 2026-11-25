
import pandas as pd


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

