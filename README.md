
# AirQuality AI

Semestralny projekt z predmetov Objektovo orientovane programovanie
a Umela inteligencia na Fakulte strojni CVUT v Prahe.

## Popis projektu

AirQuality AI je aplikacia v jazyku Python na analyzu historickych
merani kvality ovzdusia a predikciu koncentracie PM2.5 pomocou metod
strojoveho ucenia.

Projekt pracuje s hodinovymi meraniami stanice Praha 4 - Libus
z databazy CHMU OpenISKO za roky 2021-2025.

Spracovavane znecistujuce latky:
- PM2.5
- PM10
- NO2
- O3

Aplikacia poskytuje:
- nacitavanie a cistenie historickych dat,
- statisticku a korelacnu analyzu,
- vizualizaciu merani,
- pripravu vstupnych atributov,
- trenovanie a porovnavanie regresnych modelov,
- predikciu PM2.5 na 1, 6 a 24 hodin,
- porovnanie s jednoduchym baseline modelom,
- Discord bota na zobrazovanie vysledkov.

Projekt nepracuje so zivymi meraniami. Predikcie v Discord botovi
maju demonstracny charakter a vychadzaju z historickych dat.

## Pouzite technologie

- Python
- pandas a NumPy
- scikit-learn
- matplotlib
- joblib
- discord.py
- python-dotenv

## Predikcne modely

Implementovane su tri regresne modely:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

Ako referencny model sa pouziva Persistence Baseline,
ktory predpoklada, ze buduca koncentracia bude rovnaka
ako posledna namerana hodnota.

Vsetky regresne modely pouzivaju spolocne rozhranie
PredictionModel s metodami train() a predict().

## Vstupne atributy

Projekt porovnava tri varianty vstupov:

- A: aktualna PM2.5, historicke hodnoty PM2.5 (1, 3 a 6 hodin)
  a casove atributy (hodina, den v tyzdni, mesiac).
- B: variant A doplneny o PM10.
- C: variant B doplneny o NO2 a O3.

Predikcne horizonty su 1, 6 a 24 hodin.

## Rozdelenie dat

Data sa rozdeluju chronologicky:

- Trening: 2021-2023
- Validacia: 2024
- Testovanie: 2025

Na validacnej mnozine sa porovnava 27 kombinacii modelov,
variantov vstupov a predikcnych horizontov.

Najlepsie konfiguracie sa nasledne trenuju na rokoch 2021-2024
a vyhodnocuju na nezavislej testovacej mnozine za rok 2025.

## Vysledky

Najlepsie modely podla validacnej chyby MAE:

| Horizont | Model | Variant |
|----------|-------|---------|
| 1 h | Linear Regression | C |
| 6 h | Random Forest | C |
| 24 h | Random Forest | C |

Porovnanie MAE na testovacom roku 2025:

| Horizont | Baseline MAE | Model MAE | Zlepsenie |
|----------|--------------|-----------|-----------|
| 1 h | 3.966 | 3.651 | 7.9 % |
| 6 h | 6.935 | 5.410 | 22.0 % |
| 24 h | 7.691 | 6.741 | 12.4 % |

Hodnoty MAE su v ug/m3.

Vsetky tri modely dosiahli nizsiu chybu MAE ako baseline.
Pri horizonte 1 hodina vsak zlepsenie nedosiahlo cielovych 10 %.

Podrobne vysledky sa nachadzaju v:
- outputs/results/best_models.csv
- outputs/results/test_results_2025.csv

## Struktura projektu

- src/data_loader.py - nacitavanie ZIP archivov CHMU
- src/data_processor.py - cistenie a spajanie merani
- src/data_analyzer.py - statistiky, korelacie a mutual information
- src/feature_engineering.py - tvorba vstupov a cielov
- src/model_evaluator.py - vyhodnotenie predikcii
- src/visualizer.py - tvorba grafov
- src/air_quality_app.py - hlavna aplikacna trieda
- src/models/ - implementacie predikcnych modelov
- tests/ - automaticke testy
- prepare_data.py - priprava vstupnych ZIP suborov
- main.py - spracovanie dat, analyza a validacne experimenty
- analyze_features.py - analyza vstupnych atributov
- train.py - trenovanie finalnych modelov
- evaluate_models.py - vyhodnotenie na roku 2025
- bot_main.py - Discord bot

## Instalacia

Vytvorenie virtualneho prostredia:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Instalacia zavislosti:

```powershell
python -m pip install -r requirements.txt
```

## Priprava dat

Povodny archiv CHMU OpenISKO je potrebne umiestnit do:

```text
data/OpenISKO_1969_2025.zip
```

Nasledne spustit:

```powershell
python prepare_data.py
```

Skript vyberie potrebne ZIP subory pre roky 2021-2025
do priecinka data/raw/.

Vstupne data nie su sucastou GitHub repozitara.

## Spustenie spracovania a analyzy

```powershell
python main.py
```

Skript nacita a vycisti merania, vytvori grafy,
vykona analyzu a porovna regresne modely.

Spracovany dataset sa ulozi do data/processed/.

## Trenovanie finalnych modelov

```powershell
python train.py
```

Modely sa ulozia do outputs/models/ vo formate joblib.

## Finalne vyhodnotenie

```powershell
python evaluate_models.py
```

Vysledky testovania sa ulozia do outputs/results/.

## Discord bot

Najskor vytvorit subor .env podla .env.example:

```powershell
Copy-Item .env.example .env
```

V subore .env nastavit vlastny Discord token:

```text
DISCORD_TOKEN=vas_discord_token
```

Bot vyzaduje zapnuty Message Content Intent
v Discord Developer Portal.

Spustenie:

```powershell
python bot_main.py
```

Dostupne prikazy:

- !pomoc - zoznam prikazov
- !stav - posledne historicke merania
- !graf pm25 2025-01-01 2025-01-07 - graf merani
- !statistiky pm25 2025-01-01 2025-01-31 - statistiky
- !predikcia 6 - predikcia PM2.5 o 6 hodin

Pred spustenim bota musia existovat spracovane data
a natrenovane modely.

## Testovanie

Projekt obsahuje automaticke testy nacitavania dat,
ich spracovania, tvorby atributov, predikcnych modelov
a hlavnej aplikacnej triedy.

Spustenie testov:

```powershell
python -m tests.test_data_loader
python -m tests.test_data_processor
python -m tests.test_feature_engineering
python -m tests.test_prediction_models
python -m tests.test_air_quality_app
```

## Poznamky

- Dataset a natrenovane modely sa na GitHub nenahravaju.
- Subor .env s Discord tokenom je ignorovany pomocou .gitignore.
- Vsetky casove znacky merani sa spracovavaju v UTC.
- Historicke predikcie nie su aktualnou predpovedou kvality ovzdusia.

## Zdroj dat

Cesky hydrometeorologicky ustav (CHMU) - OpenISKO,
historicke merania kvality ovzdusia, stanica Praha 4 - Libus.
