
"""
AirQuality AI - automaticke testovanie aplikacie.

Pytest zbiera testovacie funkcie a vyhodnocuje ich prikazy assert.
"""

import pandas as pd

from src.air_quality_app import AirQualityApp


def create_test_app():
    """
    Vytvori aplikaciu s jednoduchymi testovacimi datami.

    Vracia AirQualityApp so styrmi rucne zvolenymi meraniami. Zname koncentracie umoznia
    overit hranice dni a statistiky bez zavislosti od suborov alebo modelov.
    """

    # Vytvorime objekt hlavnej aplikacie.
    app = AirQualityApp()

    # Pripravime testovaci dataset.
    # Nepotrebujeme nacitavat skutocne CSV subory.
    app.data = pd.DataFrame({
        "datetime": pd.to_datetime([
            "2025-01-01 00:00",
            "2025-01-01 01:00",
            "2025-01-02 00:00",
            "2025-01-02 23:00"
        ], utc=True),

        "pm25": [10.0, 20.0, 30.0, 40.0],
        "pm10": [15.0, 25.0, 35.0, 45.0],
        "no2": [5.0, 10.0, None, 20.0],
        "o3": [40.0, 50.0, 60.0, 70.0]
    })

    return app


def test_history():
    """
    Overi spravnost vyberu historickych merani.

    Posledny riadok je 2. januara o 23:00, preto test zachyti predcasne ukoncenie intervalu.
    assert vyvola AssertionError, ak je podmienka nepravdiva, co pytest vykaze ako neuspech.
    """

    app = create_test_app()

    history = app.get_history(
        "pm25",
        "2025-01-01",
        "2025-01-02"
    )

    # Musime dostat vsetky styri zaznamy.
    assert len(history) == 4

    # Overime prvu a poslednu hodnotu.
    assert history["pm25"].iloc[0] == 10.0
    assert history["pm25"].iloc[-1] == 40.0

    print("Test historie: OK")


def test_statistics():
    """
    Overi spravnost vypoctu statistik.

    Synteticke hodnoty 10, 20, 30 a 40 maju priemer aj median 25. Ocakavane minimum, maximum
    a pocet su odvoditelne priamo z tychto styroch hodnot.
    """

    app = create_test_app()

    stats = app.get_statistics(
        "pm25",
        "2025-01-01",
        "2025-01-02"
    )

    # Priemer: (10 + 20 + 30 + 40) / 4 = 25.
    assert stats["count"] == 4
    assert stats["mean"] == 25.0
    assert stats["median"] == 25.0
    assert stats["min"] == 10.0
    assert stats["max"] == 40.0

    print("Test statistik: OK")


def test_missing_values():
    """
    Overi spracovanie chybajucich merani.

    Stlpec no2 obsahuje jednu chybajucu hodnotu. Zahrnuty interval ma styri casy, no
    statistika pocita iba tri dostupne koncentracie.
    """

    app = create_test_app()

    stats = app.get_statistics(
        "no2",
        "2025-01-01",
        "2025-01-02"
    )

    # NO2 obsahuje jednu chybajucu hodnotu.
    assert stats["count"] == 3

    print("Test chybajucich hodnot: OK")


def test_invalid_pollutant():
    """
    Overi, ze neznama latka vyvola chybu.

    Neznamy kod musi prejst do vetvy ValueError. Navrat z except ukonci uspesny test. Ak
    aplikacia chybu nevyvola, vykona sa assert False.
    """

    app = create_test_app()

    try:
        app.get_history(
            "abc",
            "2025-01-01",
            "2025-01-02"
        )

    except ValueError:
        print("Test neplatnej latky: OK")
        return

    # Ak nevznikla chyba, test musi zlyhat.
    assert False, "Neznama latka nevyvolala ValueError"


def test_invalid_date():
    """
    Overi, ze neplatny datum vyvola chybu.

    Vstup s neplatnym datumom ma vyvolat ValueError. Chyba ineho typu sa nespracuje a bez
    vynimky test zlyha na assert False.
    """

    app = create_test_app()

    try:
        app.get_history(
            "pm25",
            "2025-02-29",
            "2025-03-01"
        )

    except ValueError:
        print("Test neplatneho datumu: OK")
        return

    # Ak nevznikla chyba, test musi zlyhat.
    assert False, "Neplatny datum nevyvolal ValueError"


class TestPredictionModel:
    """
    Jednoduchy model pre testovanie predikcii.

    Namiesto skutocneho ML modelu vracia
    vzdy rovnaku koncentraciu PM2.5.

    Testovacia nahrada skutocneho regresora bez nauceneho stavu. Poskytuje metodu predict s
    rovnakym sposobom volania, takze AirQualityApp moze pouzit nahradu vdaka rovnakemu
    rozhraniu bez dedicnosti.
    """

    def predict(self, X):
        """
        Vrati jednu testovaciu predikciu.

        X vzniklo v AirQualityApp. Overujeme pocet a vybrane nazvy stlpcov a vratime zoznam s
        konstantou. To izoluje kontrolu aplikacie od presnosti algoritmu.
        """

        # Skontrolujeme pocet vstupnych atributov.
        assert X.shape[1] == 10

        # Skontrolujeme nazvy niektorych atributov.
        assert "pm25" in X.columns
        assert "pm10" in X.columns
        assert "no2" in X.columns
        assert "o3" in X.columns

        # Vratime znamu testovaciu hodnotu.
        return [15.5]


def test_prediction():
    """
    Overi spravnost predikcie a cieloveho casu.

    Synteticka hodinova os a model s konstantnym vystupom umoznuju overit hodnotu, horizont a
    posun casu pre 1, 6 a 24 h. Ten isty postup testuje zostavenie variantu C bez pristupu na
    disk.
    """

    app = create_test_app()

    # Pripravime 30 hodin testovacich merani.
    # Potrebujeme ich aj pre historicke lag atributy.
    app.data = pd.DataFrame({
        "datetime": pd.date_range(
            "2025-01-01",
            periods=30,
            freq="h",
            tz="UTC"
        ),
        "pm25": [10.0] * 30,
        "pm10": [15.0] * 30,
        "no2": [8.0] * 30,
        "o3": [40.0] * 30
    })

    # Namiesto skutocnych modelov pouzijeme testovacie.
    app.models = {
        1: TestPredictionModel(),
        6: TestPredictionModel(),
        24: TestPredictionModel()
    }

    # Konfiguracie nasich testovacich modelov.
    # Testovaci model ocakava 10 atributov (variant C).
    app.model_info = {
        1: {"name": "Test model", "variant": "C"},
        6: {"name": "Test model", "variant": "C"},
        24: {"name": "Test model", "variant": "C"}
    }

    # Overime vsetky tri predikcne horizonty.
    for horizon in [1, 6, 24]:

        result = app.predict_pm25(horizon)

        # Testovaci model musi vratit hodnotu 15.5.
        assert result["prediction"] == 15.5

        # Overime spravny horizont.
        assert result["horizon"] == horizon

        # Cielovy cas musi byt posunuty o dany horizont.
        expected_time = (
            result["source_datetime"]
            + pd.Timedelta(hours=horizon)
        )

        assert result["target_datetime"] == expected_time

    print("Test predikcii: OK")


def test_invalid_horizon():
    """
    Overi odmietnutie nepodporovaneho horizontu.

    Pre 12 hodin chyba kluc v slovniku modelov. Test ocakava ValueError namiesto pokusu
    predikovat.
    """

    app = create_test_app()

    try:
        # Model pre 12 hodin nemame dostupny.
        app.predict_pm25(12)

    except ValueError:
        print("Test neplatneho horizontu: OK")
        return

    assert False, "Neplatny horizont nevyvolal ValueError"



def main():
    """
    Spusti vsetky automaticke testy.

    Pri priamom spusteni zavola jednotlive automaticke kontroly. Pytest ich zbiera podla ich
    vlastnych mien.
    """

    print("=== Testovanie AirQuality AI ===")

    test_history()
    test_statistics()
    test_missing_values()
    test_invalid_pollutant()
    test_invalid_date()

    test_prediction()
    test_invalid_horizon()

    print("\nVsetky testy boli uspesne.")


if __name__ == "__main__":
    main()
