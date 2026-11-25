
import pandas as pd


class DataProcessor:
    """
    Trieda na spracovanie a cistenie merani CHMU.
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
        """

        # Vytvorime kopiu povodnych dat.
        cleaned = data.copy()

        # Prevedieme casovy stlpec na datetime v UTC.
        cleaned["START_TIME"] = pd.to_datetime(
            cleaned["START_TIME"],
            utc=True,
            errors="coerce"
        )

        # Prevedieme koncentracie na ciselny typ.
        cleaned["VALUE"] = pd.to_numeric(
            cleaned["VALUE"],
            errors="coerce"
        )

        # Merania ineho typu ako 9 oznacime ako neplatne.
        cleaned.loc[
            cleaned["ID_VALUE_TYPE"] != 9, "VALUE"
        ] = float("nan")

        # Neplatne casove znacky odstranime.
        cleaned = cleaned.dropna(subset=["START_TIME"])

        # Zoradime merania podla casu.
        cleaned = cleaned.sort_values("START_TIME")

        # Obnovime cislovanie riadkov.
        cleaned = cleaned.reset_index(drop=True)

        # Vratime vycistenu tabulku.
        return cleaned


    def check_duplicates(self, data: pd.DataFrame) -> int:
        """
        Zisti pocet duplicitnych casovych znaciek.

        Vracia pocet duplicitnych riadkov.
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
        """

        # Zoznam tabuliek, ktore budeme spajat.
        tables = []

        # Prechadzame vsetky nacitane datasety.
        for (year, pollutant), data in datasets.items():

            # Vycistime povodne merania.
            cleaned = self.clean(data)

            # Skontrolujeme duplicitne casy.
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

        # Spojime vsetky tabulky podla casu.
        merged = pd.concat(tables, axis=1)

        # Odstranime opakujuce sa stlpce.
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

        # Doplnime pripadne chybajuce hodiny.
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