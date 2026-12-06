
import pandas as pd
from sklearn.feature_selection import mutual_info_regression


class DataAnalyzer:
    """
    Trieda na statisticku analyzu kvality ovzdusia.

    Oddeluje popisnu statistiku a analyzu suvislosti od nacitavania, grafov a trenovania.
    Nema vlastny stav. main.py a analyze_features.py jej odovzdavaju pripravene tabulky,
    Visualizer pouziva vypocitane vysledky.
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

        data obsahuje styri stlpce koncentracii. agg aplikuje viac agregacii na kazdy stlpec
        a pri tychto vypoctoch preskakuje NaN. count pocita platne hodnoty, mean je
        aritmeticky priemer a median deli zoradene hodnoty na polovice. std a var meraju
        rozptylenie s menovatelom n - 1. Transpozicia dava latky do riadkov a ukazovatele do
        stlpcov.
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

        data dodava stlpce koncentracii. Pearsonov koeficient porovnava spolocne kolisanie
        dvojice po zohladneni ich smerodajnych odchylok. Pandas pouzije riadky platne pre
        danu dvojicu. Skore blizko 1 znamena silny kladny linearny vztah, blizko -1 zaporny a
        blizko 0 slaby linearny vztah. Korelacia sama osebe nedokazuje pricinu. Pri
        konstantnom stlpci moze byt vysledok NaN.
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

        X obsahuje kandidatov na vstupy a y pozorovane buduce PM2.5 v rovnakom poradi.
        Funkcia odhaduje, kolko znalost kazdeho atributu znizuje neistotu o cieli. Zachyti aj
        nelinearne vazby, nema znamienko a vacsie skore znamena silnejsiu odhadnutu
        zavislost. Nulovy odhad sam osebe nedokazuje nezavislost. Vracia zoradenu Series s
        nazvami atributov.
        """

        # Vytvorime kopiu vstupov.
        X_clean = X.copy()

        # median() pripravi jednu nahradu na stlpec a fillna ich priradi podla nazvov. Skript
        # posiela iba treningove riadky,
        # takze doplnenie nepouziva hodnoty z validacie ani testu. Pri uplne prazdnom stlpci
        # zostane median aj po doplneni NaN.
        # vypocitanymi iba z tychto treningovych dat.
        X_clean = X_clean.fillna(X_clean.median())

        # Odhad vyuziva vzdialenosti k susedom vo vzorkach. discrete_features=False povazuje
        # vsetky vstupy za spojite, aj ciselne kalendarne atributy.
        # random_state=42 stabilizuje male nahodne poruchy pouzite pri zhodnych hodnotach.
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

