
"""
AirQuality AI - test hlavnej aplikacnej triedy.
"""

from src.air_quality_app import AirQualityApp
import matplotlib.pyplot as plt


def main() -> None:
    """Otestuje nacitanie dat a modelov.

    Rucne preverenie skutocnych CSV a modelov. Vypise hodnoty z AirQualityApp a ulozi a
    zobrazi grafy. Pytest sada v tests/ pouziva samostatne automaticke overenia so
    syntetickymi datami.
    """

    print("=== Test AirQualityApp ===")

    # Vytvorime hlavny objekt aplikacie.
    app = AirQualityApp()

    # Nacitame data a modely.
    app.load_data()
    app.load_models()

    # Vypiseme informacie o datasete.
    print("\nRozmery datasetu:")
    print(app.data.shape)

    # Vypiseme dostupne predikcne horizonty.
    print("\nDostupne modely:")
    print(list(app.models.keys()))


    # Otestujeme posledne dostupne merania.
    print("\n=== Posledne dostupne merania ===")

    # Zavolame metodu hlavnej aplikacie.
    latest = app.get_latest_measurements()

    # Prejdeme vsetky znecistujuce latky.
    for pollutant, measurement in latest.items():

        # Ak latka nema ziadne platne meranie.
        if measurement is None:
            print(f"{pollutant.upper()}: nedostupne")
            continue

        # Ziskame cas a koncentraciu.
        measurement_time = measurement["datetime"]
        value = measurement["value"]

        # Vypiseme hodnotu a cas merania.
        print(
            f"{pollutant.upper()}: {value:.2f} µg/m³ "
            f"| Cas: {measurement_time}"
        )



    # Otestujeme grafy vsetkych znecistujucich latok.
    print("\n=== Test historickych grafov ===")

    # Zoznam latok, ktore chceme vykreslit.
    pollutants = ["pm25", "pm10", "no2", "o3"]

    # Vykreslime postupne kazdu latku.
    for pollutant in pollutants:

        # Vytvorime graf pre prvy tyzden januara.
        fig = app.create_history_graph(
            pollutant,
            "2025-01-01",
            "2025-01-07"
        )

        # Ulozime graf podla nazvu latky.
        app.visualizer.save_graph(
            fig,
            f"history_{pollutant}_test.png"
        )

        # Zobrazime graf.
        plt.show()

        # Po zatvoreni grafu uvolnime pamat.
        plt.close(fig)


    # Otestujeme statistiky znecistujucich latok.
    print("\n=== Test statistik ===")

    # Preskumame vsetky styri latky.
    for pollutant in ["pm25", "pm10", "no2", "o3"]:

        # Ziskame statistiky za januar 2025.
        stats = app.get_statistics(
            pollutant,
            "2025-01-01",
            "2025-01-31"
        )

        # Vypiseme nazov latky.
        print(f"\nLatka: {pollutant.upper()}")

        # Vypiseme jednotlive statistiky.
        print(f"Pocet merani: {stats['count']}")
        print(f"Priemer: {stats['mean']:.2f} µg/m³")
        print(f"Median: {stats['median']:.2f} µg/m³")
        print(f"Minimum: {stats['min']:.2f} µg/m³")
        print(f"Maximum: {stats['max']:.2f} µg/m³")
        print(f"Smerodajna odchylka: {stats['std']:.2f} µg/m³")


    # Otestujeme predikcie PM2.5.
    print("\n=== Test predikcii PM2.5 ===")

    # Otestujeme vsetky dostupne horizonty.
    for horizon in [1, 6, 24]:

        # Ziskame predikciu z hlavnej aplikacie.
        result = app.predict_pm25(horizon)

        # Vypiseme cas posledneho merania.
        print(f"\nHorizont: {horizon}h")
        print(
            f"Cas vstupu: {result['source_datetime']}"
        )

        # Vypiseme cas predikovanej koncentracie.
        print(
            f"Cas predikcie: {result['target_datetime']}"
        )

        # Vypiseme predikovanu koncentraciu.
        print(
            f"Predikovana PM2.5: "
            f"{result['prediction']:.2f} µg/m³"
        )


if __name__ == "__main__":
    main()
