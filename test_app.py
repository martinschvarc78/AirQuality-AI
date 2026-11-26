
"""
AirQuality AI - test hlavnej aplikacnej triedy.
"""

from src.air_quality_app import AirQualityApp


def main() -> None:
    """Otestuje nacitanie dat a modelov."""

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


if __name__ == "__main__":
    main()
