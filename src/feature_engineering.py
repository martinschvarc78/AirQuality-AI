
import pandas as pd


class FeatureEngineering:
    """
    Trieda na pripravu vstupnych a cielovych
    premennych pre modely strojoveho ucenia.

    DataProcessor pripravi hodinovu os a tato trieda z nej sklada priklady pre regresiu.
    Pouzivaju ju skripty aj AirQualityApp, aby model pri predikcii dostal rovnake atributy
    ako pri trenovani. Objekt nema vlastny datovy stav ani specializovanych potomkov.
    """

    def __init__(self):
        """Inicializacia objektu.

        Python pri vytvoreni instancie odovzda vytvoreny objekt ako self. Tu je telo pass,
        pretoze kazda metoda pracuje s tabulkou od volajuceho.
        """
        pass

    def build(
        self,
        data: pd.DataFrame,
        horizon: int = 1
    ) -> pd.DataFrame:
        """
        Pripravi vstupne atributy a cielovu hodnotu.

        horizon: Predikcny horizont v hodinach.

        data obsahuje datetime a aktualne koncentracie pm25, pm10, no2 a o3. Vracia rozsirenu
        kopiu, kde riadok predstavuje cas vstupu t, target hodnotu PM2.5 v case t + horizon a
        target_datetime cas ciela.

        Posun pracuje podla poradia riadkov. Aby jeden riadok zodpovedal jednej hodine, vstup
        musi byt chronologicky zoradeny, s jedinecnymi casmi a suvislou hodinovou osou.
        Metoda tieto predpoklady sama nekontroluje.
        """

        # copy() umozni pridat stlpce bez upravy zdrojovej tabulky, ktoru pouzivaju aj ine
        # horizonty a analyzy.
        features = data.copy()

        # Kladny shift(1) priradi riadku v case t hodnotu z predosleho riadka, teda t - 1 h.
        # Posuny 3 a 6 zachytia aj starsiu historiu PM2.5. Na zaciatku radu a pri chybajucom
        # merani vznikne NaN.
        # Aktualna PM2.5 ostava samostatnym vstupom. Spolu s historiou dava modelu informaciu
        # o nedavnom vyvoji.
        features["pm25_lag1"] = features["pm25"].shift(1)
        features["pm25_lag3"] = features["pm25"].shift(3)
        features["pm25_lag6"] = features["pm25"].shift(6)

        # dt spristupnuje kalendarne vlastnosti stlpca datetime v jeho casovom pasme (v
        # projekte UTC).
        # Hodina 0 az 23, den tyzdna 0 az 6 od pondelka a mesiac 1 az 12 mozu pomoct zachytit
        # pravidelne zmeny.
        # Atributy sa pocitaju z casu vstupu t, ktory je pri predikcii znamy.
        features["hour"] = features["datetime"].dt.hour
        features["day_of_week"] = features["datetime"].dt.day_of_week
        features["month"] = features["datetime"].dt.month

        # Zaporny shift(-horizon) priradi riadku hodnotu z neskorsieho riadka. Napriklad pre
        # 6 h a vstup o 10:00 je ciel meranie o 16:00.
        # Poslednych horizon riadkov nema buduci riadok, preto ich target je NaN. NaN vznikne
        # aj pri chybajucom merani v case ciela.
        # Pouzitie target medzi vstupmi by prezradilo predpovedanu hodnotu a sposobilo unik
        # informacii z buducnosti.
        features["target"] = features["pm25"].shift(-horizon)

        # Timedelta pricita skutocny pocet hodin, aj ked koncentracia ciela chyba. Cas sa
        # pouzije na kontrolu hranic obdobi a na casovu os grafu.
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

        features je vystup build(). Navratova trojica obsahuje kopie tabuliek v poradi
        trening, validacia a test.

        Chronologicke delenie simuluje predpoved novsich dat zo starsich. Podmienka na
        target_datetime zabrani, aby sa model pri trenovani ucil na merani z validacie alebo
        aby sa podla vysledku z testu vyberala validacna konfiguracia. Pri horizonte 6 h je
        posledny vstup pred polnocnou hranicou o 17:00, pretoze ciel o 23:00 este patri do
        povodneho obdobia. Historicke lagy mozu siahat do predosleho obdobia, pretoze v case
        vstupu uz boli dostupne.
        """

        # Polnoc UTC je vylucna horna hranica predosleho obdobia a zahrnuta dolna hranica
        # nasledujuceho obdobia.
        # Pre trening nie je dolna hranica kodovana explicitne. Rok 2021 vyplyva zo vstupneho
        # datasetu.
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

        Parameter data je tabulka s atributmi a cielom, typicky jedna cast casoveho
        rozdelenia. Vysledok je dvojica X (DataFrame so vsetkymi desiatimi kandidatmi) a y
        (Series buducich koncentracii). Rovnaky index a poradie udrzuju spravne dvojice
        vstupov a cielov.
        """

        # dropna(subset=["target"]) odstrani iba priklady bez znamej odpovede. Chybajuce
        # vstupy ostavaju pre SimpleImputer.
        # Pri samotnej predikcii sa tento krok nepouziva, pretoze ciel je este neznamy.
        prepared = data.dropna(subset=["target"]).copy()

        # Explicitny zoznam vylucuje target, target_datetime aj samotny datetime. Model
        # dostane iba hodnoty, ktore je mozne zostavit v case t.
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

        features obsahuje datetime a target_datetime z build(). Vracia kopiu predtestovych
        zaznamov a kopiu zaznamov z roku 2025. Po vybere konfiguracie mozno do trenovania
        pridat rok 2024. Ciele z roku 2025 ostavaju odlozene pre nezavisly test. Dolna
        hranica treningu zavisi od vstupu.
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

        X je tabulka s kandidatmi na vstupy. variant urcuje rozsah merani v porovnani A/B/C.
        Metoda vrati kopiu vybranych stlpcov v stanovenom poradi, co je dolezite aj pri
        predikcii ulozenym modelom. Neznamy variant vyvola ValueError.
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

        # Variant A ma sedem vstupov z PM2.5 a kalendara. B pridava aktualne PM10, C pridava
        # navyse aktualne NO2 a O3.
        # Retazenie zoznamov pomocou + vytvori novy zoznam, takze spolocny zaklad A sa
        # nerozsiri pri vytvarani B ani C.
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
