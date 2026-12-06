
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from src.data_loader import DataLoader


def test_load_zip():
    """
    Overi nacitanie CSV dat zo ZIP archivu.

    Synteticky archiv obsahuje presne dva riadky s dopredu znamymi hodnotami a hlavickou.
    TemporaryDirectory po ukonceni with odstrani testovacie subory. Assert porovnava velkost,
    strukturu a konkretne hodnoty nacitaneho CSV.
    """

    # Vytvorime docasny priecinok pre testovacie data.
    with TemporaryDirectory() as temp_dir:

        # Vytvorime priecinok pre rok 2025.
        year_folder = Path(temp_dir) / "2025"
        year_folder.mkdir()

        # Cesta k testovaciemu ZIP suboru.
        zip_path = year_folder / "2025_40288.zip"

        # Pripravime jednoduche testovacie CSV.
        csv_content = (
            "START_TIME,ID_VALUE_TYPE,VALUE\n"
            "2025-01-01 00:00:00,9,10.5\n"
            "2025-01-01 01:00:00,9,15.2\n"
        )

        # Vytvorime ZIP archiv obsahujuci data.csv.
        with ZipFile(zip_path, "w") as archive:
            archive.writestr("data.csv", csv_content)

        # Nacitame data pomocou nasej triedy.
        loader = DataLoader(data_folder=temp_dir)
        data = loader.load_zip(2025, 40288)

        # Overime pocet nacitanych zaznamov.
        assert len(data) == 2

        # Overime nazvy stlpcov.
        assert data.columns.tolist() == [
            "START_TIME",
            "ID_VALUE_TYPE",
            "VALUE"
        ]

        # Overime nacitane hodnoty.
        assert data.loc[0, "VALUE"] == 10.5
        assert data.loc[1, "VALUE"] == 15.2
        assert data.loc[0, "ID_VALUE_TYPE"] == 9

    print("Test nacitania ZIP suboru: OK")


def test_missing_zip():
    """
    Overi spracovanie neexistujuceho ZIP suboru.

    Docasny priecinok je prazdny. FileNotFoundError musi vzniknut pri kontrole cesty. Vetva
    else v try sa vykona len bez vynimky a oznaci test za neuspesny.
    """

    with TemporaryDirectory() as temp_dir:

        loader = DataLoader(data_folder=temp_dir)

        # Pokusime sa nacitat neexistujuci archiv.
        try:
            loader.load_zip(2025, 40288)

        except FileNotFoundError:
            pass

        else:
            assert False, "Chybajuci ZIP nevyvolal FileNotFoundError"

    print("Test neexistujuceho ZIP suboru: OK")


def test_missing_csv():
    """
    Overi spracovanie ZIP archivu bez data.csv.

    Archiv existuje, ale obsahuje iny nazov. Ocakavany ValueError a cast jeho textu potvrdia,
    ze chyba vznikla pri kontrole obsahu archivu.
    """

    with TemporaryDirectory() as temp_dir:

        # Vytvorime priecinok pre rok 2025.
        year_folder = Path(temp_dir) / "2025"
        year_folder.mkdir()

        zip_path = year_folder / "2025_40288.zip"

        # V ZIP archive vytvorime iny subor.
        with ZipFile(zip_path, "w") as archive:
            archive.writestr(
                "other.csv",
                "START_TIME,VALUE\n2025-01-01,10.0\n"
            )

        loader = DataLoader(data_folder=temp_dir)

        # Nacitanie musi zlyhat, pretoze chyba data.csv.
        try:
            loader.load_zip(2025, 40288)

        except ValueError as error:
            assert "neobsahuje data.csv" in str(error)

        else:
            assert False, "Chybajuci data.csv nevyvolal ValueError"

    print("Test chybajuceho data.csv: OK")


if __name__ == "__main__":
    test_load_zip()
    test_missing_csv()
    test_missing_zip()

    print("\nVsetky testy DataLoader boli uspesne.")
