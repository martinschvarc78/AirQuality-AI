
from pathlib import Path
from zipfile import ZipFile

# Cesta k povodnemu archivu CHMU
SOURCE = Path("data/OpenISKO_1969_2025.zip")

# Priecinok pre vybrane data
DESTINATION = Path("data/raw")

# Roky, ktore chceme spracovat
YEARS = range(2021, 2026)

# Registracne ID jednotlivych latok
REGISTRATIONS = {
    "40288": "PM2.5",
    "40285": "PM10",
    "40281": "NO2",
    "40283": "O3"
}


def prepare_data():
    """Vyberie pozadovane ZIP subory z hlavneho archivu."""

    # Skontrolujeme existenciu hlavneho archivu
    if not SOURCE.is_file():
        print(f"Archiv neexistuje: {SOURCE}")
        return

    # Vytvorime vystupny priecinok
    DESTINATION.mkdir(parents=True, exist_ok=True)

    # Otvorime hlavny ZIP archiv
    with ZipFile(SOURCE, "r") as archive:

        # Ziskame zoznam vsetkych suborov
        files = archive.namelist()

        # Prechadzame jednotlive roky
        for year in YEARS:

            # Prechadzame registracne ID latok
            for registration, pollutant in REGISTRATIONS.items():

                # Nazov hladaneho suboru
                filename = f"{year}_{registration}.zip"

                # Vyhladame presnu zhodu nazvu suboru
                matches = [
                    name for name in files
                    if Path(name).name == filename
                ]

                if len(matches) == 1:

                    # Vytvorime priecinok daneho roka
                    year_folder = DESTINATION / str(year)
                    year_folder.mkdir(parents=True, exist_ok=True)

                    # Cesta k vystupnemu suboru
                    output = year_folder / filename

                    # Nacitame obsah vnutorneho ZIP suboru
                    with archive.open(matches[0]) as source:
                        # Zapiseme ho do noveho suboru
                        with open(output, "wb") as target:
                            import shutil
                            shutil.copyfileobj(source, target)

                    print(f"OK: {year} - {pollutant}")

                elif len(matches) == 0:
                    print(f"CHYBA: {filename} sa nenasiel")

                else:
                    print(f"POZOR: Viacero zhod pre {filename}")


if __name__ == "__main__":
    prepare_data()
