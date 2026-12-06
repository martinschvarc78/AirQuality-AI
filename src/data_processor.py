
import pandas as pd


class DataProcessor:
    """
    Trieda na spracovanie a cistenie merani CHMU.

    Prijima surove tabulky z DataLoader a vytvara ich spolocnu hodinovu podobu pre
    statistiky, grafy a FeatureEngineering. Neuchovava nacitane data v objekte. Pravidla
    cistenia sa daju pouzit aj na synteticke tabulky v testoch.
    """

    def __init__(self):
        """
        Inicializacia objektu DataProcessor.
        """
        pass

    def clean(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Vycisti nacitane merania jednej veliciny.

        Neplatne merania nahradi hodnotou NaN.
        Cas prevedie do formatu datetime v UTC.

        data musi obsahovat START_TIME, VALUE a ID_VALUE_TYPE. Vracia novu tabulku s ciselne
        spracovanou koncentraciou a casom prevedenym na UTC. Poradie zaznamov sa upravi podla
        casu.
        """

        # Vytvorime kopiu povodnych dat.
        cleaned = data.copy()

        # utc=True interpretuje cas bez pasma ako UTC a cas s posunom prevedie na UTC. Casova
        # os tak pouziva jeden referencny ramec.
        # errors="coerce" premeni neparsovatelny cas na NaT, ktory mozno odstranit spolocnym
        # filtrom.
        cleaned["START_TIME"] = pd.to_datetime(
            cleaned["START_TIME"],
            utc=True,
            errors="coerce"
        )

        # to_numeric prevedie ciselne retazce na cisla. errors="coerce" oznaci neciselne
        # hodnoty ako NaN, teda chybajucu koncentraciu.
        cleaned["VALUE"] = pd.to_numeric(
            cleaned["VALUE"],
            errors="coerce"
        )

        # Projekt povazuje za platne merania s ID_VALUE_TYPE rovnym 9. loc pouzije logicku
        # masku na riadky a zmeni len stlpec VALUE.
        # NaN umozni zachovat existujuci cas aj pri neplatnom merani. Nula by sa spravala ako
        # skutocne meranie.
        cleaned.loc[
            cleaned["ID_VALUE_TYPE"] != 9, "VALUE"
        ] = float("nan")

        # Neplatne casove znacky odstranime.
        cleaned = cleaned.dropna(subset=["START_TIME"])

        # Zoradime merania podla casu.
        cleaned = cleaned.sort_values("START_TIME")

        # reset_index(drop=True) po zoradeni vytvori novy ciselny index bez ulozenia
        # povodnych oznaceni riadkov do stlpca.
        cleaned = cleaned.reset_index(drop=True)

        # Vratime vycistenu tabulku.
        return cleaned


    def check_duplicates(self, data: pd.DataFrame) -> int:
        """
        Zisti pocet duplicitnych casovych znaciek.

        Vracia pocet duplicitnych riadkov.

        data je tabulka so START_TIME. duplicated standardne oznaci druhy a kazdy dalsi
        vyskyt casu. Sucet masky pocita nadbytocne riadky, napriklad tri rovnake casy daju
        vysledok dva.
        """

        # Skontrolujeme duplicity v stlpci START_TIME.
        duplicates = data.duplicated(
            subset=["START_TIME"]
        )

        # Spocitame duplicitne zaznamy.
        duplicate_count = duplicates.sum()

        # Vratime pocet ako cele cislo.
        return int(duplicate_count)

    def merge_pollutants(
        self, datasets: dict
    ) -> pd.DataFrame:
        """
        Spoji merania vsetkych styroch velicin
        do jednej hodinovej tabulky.

        datasets je slovnik z DataLoader, kde kluc obsahuje rok a latku. Vystup ma jeden
        riadok na hodinu a pre kazdu z latok pm25, pm10, no2 a o3 jeden stlpec. Cas sa
        pouzije ako kluc pri spajani tabuliek a nakoniec sa vrati do stlpca datetime.
        """

        # Zoznam tabuliek, ktore budeme spajat.
        tables = []

        # Prechadzame vsetky nacitane datasety.
        for (year, pollutant), data in datasets.items():

            # Vycistime povodne merania.
            cleaned = self.clean(data)

            # Duplicity sa overuju po prevode na UTC a v ramci jednej vstupnej tabulky.
            # ValueError zastavi spajanie a uvedie rok, latku aj pocet.
            duplicates = self.check_duplicates(cleaned)

            if duplicates > 0:
                raise ValueError(
                    f"Duplicity: {year} - {pollutant}: {duplicates}"
                )

            # Vyberieme iba cas a koncentraciu.
            cleaned = cleaned[["START_TIME", "VALUE"]].copy()

            # Premenujeme koncentraciu podla latky.
            cleaned = cleaned.rename(
                columns={"VALUE": pollutant}
            )

            # Nastavime cas ako index tabulky.
            cleaned = cleaned.set_index("START_TIME")

            # Ulozime tabulku na neskorsie spojenie.
            tables.append(cleaned)

        # concat s axis=1 sklada tabulky vedla seba a zarovna ich podla casoveho indexu.
        # Zahrnie casy zo vsetkych vstupov.
        merged = pd.concat(tables, axis=1)

        # Kazdy rok vytvoril samostatny stlpec pre tu istu latku. T vymeni riadky a stlpce,
        # aby groupby(level=0) zoskupilo rovnake nazvy latok.
        # first() vyberie pre kazdy cas prvu dostupnu hodnotu v skupine stlpcov. Druhe T
        # obnovi povodnu orientaciu.
        merged = merged.T.groupby(level=0).first().T

        # Zoradime zaznamy podla casu.
        merged = merged.sort_index()

        # Vytvorime suvisly hodinovy index UTC.
        hourly_index = pd.date_range(
            start=merged.index.min(),
            end=merged.index.max(),
            freq="h",
            tz="UTC"
        )

        # reindex zachova merania zodpovedajuce hodinovym znackam a doplni prazdne hodiny s
        # NaN.
        # Hranice osi su prve a posledne dostupne casy. Suvislost je dolezita pre shift,
        # ktory pocita riadky.
        merged = merged.reindex(hourly_index)

        # Pomenujeme index a prevedieme ho na stlpec.
        merged.index.name = "datetime"
        merged = merged.reset_index()

        # Usporiadame stlpce.
        merged = merged[
            ["datetime", "pm25", "pm10", "no2", "o3"]
        ]

        return merged

    def save_data(
        self,
        data: pd.DataFrame,
        filename: str = "air_quality_2021_2025.csv"
    ) -> None:
        """
        Ulozi spracovane merania do CSV suboru.

        data je vysledna hodinova tabulka. filename urcuje nazov CSV v data/processed. mkdir
        s parents=True vytvori aj chybajucich rodicov a exist_ok=True toleruje existujuci
        priecinok. to_csv s index=False zapisuje datetime ako bezny stlpec bez pomocneho
        ciselneho indexu.
        """

        # Import kniznice na pracu s cestami.
        from pathlib import Path

        # Vytvorime cestu k vystupnemu priecinku.
        output_folder = Path("data/processed")

        # Ak priecinok neexistuje, vytvorime ho.
        output_folder.mkdir(
            parents=True,
            exist_ok=True
        )

        # Zostavime uplnu cestu k suboru.
        output_path = output_folder / filename

        # Ulozime DataFrame do CSV.
        data.to_csv(
            output_path,
            index=False
        )

        # Vypiseme potvrdenie o ulozeni.
        print(f"Data boli ulozene do: {output_path}")