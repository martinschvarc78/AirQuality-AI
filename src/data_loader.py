
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


class DataLoader:
    """
    Trieda na nacitavanie historickych merani CHMU
    zo ZIP archivov.
    """

    def __init__(self, data_folder: str = "data/raw"):
        """
        Inicializuje objekt DataLoader.

        data_folder: Priecinok s historickymi datami.
        """

        # Ulozime cestu k priecinku so vstupnymi datami.
        self.data_folder = Path(data_folder)

    def load_zip(
        self, year: int, registration_id: int
    ) -> pd.DataFrame:
        """
        Nacita data.csv z vybraneho ZIP archivu.

        year: Rok merania (napr. 2025).
        registration_id: ID registracie (napr. 40288).

        Vracia tabulku pandas DataFrame.
        """

        # Zostavime nazov ZIP suboru.
        filename = f"{year}_{registration_id}.zip"

        # Vytvorime cestu k suboru podla roku.
        file_path = self.data_folder / str(year) / filename

        # Skontrolujeme, ci subor existuje.
        if not file_path.is_file():
            raise FileNotFoundError(
                f"Subor neexistuje: {file_path}"
            )

        # Otvorime ZIP archiv na citanie.
        with ZipFile(file_path, "r") as archive:

            # Ziskame zoznam suborov v archive.
            files = archive.namelist()

            # Skontrolujeme pritomnost data.csv.
            if "data.csv" not in files:
                raise ValueError(
                    f"Archiv {filename} neobsahuje data.csv"
                )

            # Otvorime data.csv priamo v ZIP archive.
            with archive.open("data.csv") as csv_file:

                # Nacitame CSV do tabulky pandas.
                data = pd.read_csv(csv_file)

        # Vratime nacitanu tabulku.
        return data

    def load_all(self) -> dict:
        """
        Nacita vsetky styri veliciny za roky 2021-2025.

        Vracia slovnik, ktory obsahuje nacitane
        DataFrame tabulky.
        """

        # Registracne ID jednotlivych latok
        pollutants = {
            "pm25": 40288,
            "pm10": 40285,
            "no2": 40281,
            "o3": 40283
        }

        # Slovnik na ulozenie nacitanych dat
        datasets = {}

        # Prejdeme jednotlive roky
        for year in range(2021, 2026):

            # Prejdeme jednotlive znecistujuce latky
            for pollutant, registration_id in pollutants.items():

                # Nacitame konkretny ZIP archiv
                data = self.load_zip(year, registration_id)

                # Ulozime tabulku pod jednoznacnym klucom
                datasets[(year, pollutant)] = data

                # Vypiseme informaciu o nacitani
                print(
                    f"Nacitane: {year} - {pollutant}, "
                    f"pocet zaznamov: {len(data)}"
                )

        # Vratime vsetky nacitane tabulky
        return datasets

