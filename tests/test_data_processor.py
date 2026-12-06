
import pandas as pd

from src.data_processor import DataProcessor


def test_clean():
    """
    Overi cistenie historickych merani CHMU.

    Paticu rucne zvolenych riadkov pouzivame na rozlisenie zleho casu, neplatneho typu a
    neciselnej koncentracie. Prvy pripad znizi pocet riadkov na styri. Zostavajuce dva
    pripady maju uchovat cas a vyrobit NaN. pd.isna je vhodne, lebo NaN sa nerovna samo sebe.
    """

    # Vytvorime testovacie merania.
    # Obsahuju neplatny cas, neplatne meranie
    # aj koncentraciu, ktora nie je cislo.
    data = pd.DataFrame({
        "START_TIME": [
            "2025-01-01 02:00:00",
            "2025-01-01 00:00:00",
            "2025-01-01 01:00:00",
            "neplatny-cas",
            "2025-01-01 03:00:00"
        ],
        "ID_VALUE_TYPE": [9, 9, 7, 9, 9],
        "VALUE": ["12.5", "8.0", "40.0", "5.0", "chyba"]
    })

    processor = DataProcessor()

    # Vycistime merania.
    cleaned = processor.clean(data)

    # Neplatny cas musi byt odstraneny.
    assert len(cleaned) == 4

    # Casove znacky musia byt zoradene.
    assert cleaned["START_TIME"].is_monotonic_increasing

    # Cas musi byt prevedeny do UTC.
    assert str(cleaned["START_TIME"].dt.tz) == "UTC"

    # Overime spravne platne koncentracie.
    assert cleaned.loc[0, "VALUE"] == 8.0
    assert cleaned.loc[2, "VALUE"] == 12.5

    # Neplatny typ merania sa nahradi NaN.
    assert pd.isna(cleaned.loc[1, "VALUE"])

    # Nekorektna koncentracia sa nahradi NaN.
    assert pd.isna(cleaned.loc[3, "VALUE"])

    # Povodne vstupne data sa nesmu zmenit.
    assert len(data) == 5
    assert data.loc[0, "VALUE"] == "12.5"

    print("Test cistenia dat: OK")


def test_duplicates():
    """
    Overi detekciu duplicitnych casovych znaciek.

    Tri vyskyty jedneho casu znamenaju dva nadbytocne riadky. Po drop_duplicates ostane prvy
    a druhy assert overi nulovy pocet duplicit.
    """

    # Vytvorime merania s opakujucimi sa casmi.
    data = pd.DataFrame({
        "START_TIME": [
            "2025-01-01 00:00:00",
            "2025-01-01 01:00:00",
            "2025-01-01 00:00:00",
            "2025-01-01 02:00:00",
            "2025-01-01 00:00:00"
        ],
        "ID_VALUE_TYPE": [9, 9, 9, 9, 9],
        "VALUE": [10.0, 15.0, 11.0, 20.0, 12.0]
    })

    processor = DataProcessor()

    # Najskor vycistime a zoradime merania.
    cleaned = processor.clean(data)

    # Cas 00:00 sa vyskytuje trikrat.
    # Dva zaznamy su teda duplicitne.
    duplicate_count = processor.check_duplicates(cleaned)

    assert duplicate_count == 2

    # Overime aj data bez duplicit.
    unique_data = cleaned.drop_duplicates(
        subset=["START_TIME"]
    )

    assert processor.check_duplicates(unique_data) == 0

    print("Test duplicitnych casovych znaciek: OK")


def test_merge_pollutants():
    """
    Overi spojenie styroch latok a doplnenie
    chybajucich hodin.

    Kazda latka ma synteticke riadky o polnoci a o 02:00. Vysledok ma mat tri hodiny. Stredny
    riadok obsahuje same NaN, kym o 02:00 chyba len NO2 pre typ 7. Assert zaroven overuje
    zarovnanie zvysnych koncentracii a jedinecnost casov.
    """

    # V datach chyba meranie o 01:00.
    times = [
        "2025-01-01 00:00:00",
        "2025-01-01 02:00:00"
    ]

    # Pripravime testovacie merania styroch latok.
    datasets = {
        (2025, "pm25"): pd.DataFrame({
            "START_TIME": times,
            "ID_VALUE_TYPE": [9, 9],
            "VALUE": [10.0, 30.0]
        }),

        (2025, "pm10"): pd.DataFrame({
            "START_TIME": times,
            "ID_VALUE_TYPE": [9, 9],
            "VALUE": [20.0, 40.0]
        }),

        (2025, "no2"): pd.DataFrame({
            "START_TIME": times,
            "ID_VALUE_TYPE": [9, 7],
            "VALUE": [5.0, 15.0]
        }),

        (2025, "o3"): pd.DataFrame({
            "START_TIME": times,
            "ID_VALUE_TYPE": [9, 9],
            "VALUE": [60.0, 80.0]
        })
    }

    processor = DataProcessor()

    # Spojime merania do jednej tabulky.
    merged = processor.merge_pollutants(datasets)

    # Overime spravne nazvy stlpcov.
    assert merged.columns.tolist() == [
        "datetime", "pm25", "pm10", "no2", "o3"
    ]

    # Musia existovat tri hodinove zaznamy.
    assert len(merged) == 3

    # Overime doplnenie chybajucej hodiny.
    assert merged.loc[1, "datetime"] == pd.Timestamp(
        "2025-01-01 01:00:00",
        tz="UTC"
    )

    # Overime spravne spojenie hodnot o 00:00.
    assert merged.loc[0, "pm25"] == 10.0
    assert merged.loc[0, "pm10"] == 20.0
    assert merged.loc[0, "no2"] == 5.0
    assert merged.loc[0, "o3"] == 60.0

    # V doplnenej hodine chybaju vsetky merania.
    assert merged.loc[1, [
        "pm25", "pm10", "no2", "o3"
    ]].isna().all()

    # Neplatne meranie NO2 o 02:00 musi byt NaN.
    assert pd.isna(merged.loc[2, "no2"])

    # Ostatne platne merania sa zachovaju.
    assert merged.loc[2, "pm25"] == 30.0
    assert merged.loc[2, "pm10"] == 40.0
    assert merged.loc[2, "o3"] == 80.0

    # Overime, ze casove znacky su jedinecne.
    assert not merged["datetime"].duplicated().any()

    print("Test spojenia styroch latok: OK")


def test_merge_duplicates():
    """
    Overi, ze spajanie dat odmietne duplicitne merania.

    Rovnake casy PM2.5 su zamerne a lisia sa hodnotou. ValueError s textom Duplicity overuje,
    ze spracovanie ich odmietne pred spojenim. Vetva else zlyha, ked metoda skonci bez chyby.
    """

    # PM2.5 obsahuje dva zaznamy s rovnakym casom.
    datasets = {
        (2025, "pm25"): pd.DataFrame({
            "START_TIME": [
                "2025-01-01 00:00:00",
                "2025-01-01 00:00:00"
            ],
            "ID_VALUE_TYPE": [9, 9],
            "VALUE": [10.0, 15.0]
        }),

        (2025, "pm10"): pd.DataFrame({
            "START_TIME": ["2025-01-01 00:00:00"],
            "ID_VALUE_TYPE": [9],
            "VALUE": [20.0]
        }),

        (2025, "no2"): pd.DataFrame({
            "START_TIME": ["2025-01-01 00:00:00"],
            "ID_VALUE_TYPE": [9],
            "VALUE": [5.0]
        }),

        (2025, "o3"): pd.DataFrame({
            "START_TIME": ["2025-01-01 00:00:00"],
            "ID_VALUE_TYPE": [9],
            "VALUE": [60.0]
        })
    }

    processor = DataProcessor()

    # Pri duplicitnych meraniach ocakavame ValueError.
    try:
        processor.merge_pollutants(datasets)

    except ValueError as error:
        assert "Duplicity" in str(error)

    else:
        assert False, "Duplicitne merania nevyvolali ValueError"

    print("Test odmietnutia duplicit: OK")


if __name__ == "__main__":
    test_clean()
    test_duplicates()
    test_merge_pollutants()
    test_merge_duplicates()

    print("\nVsetky testy DataProcessor boli uspesne.")
