
"""
AirQuality AI - Discord bot.

Spustenie Discord bota a zakladne prikazy.
"""

import os

import discord
from discord.ext import commands
from dotenv import load_dotenv
from src.air_quality_app import AirQualityApp
from io import BytesIO
import matplotlib.pyplot as plt


# load_dotenv nacita hodnoty z .env do prostredia procesu. getenv nasledujucim volanim ziska
# DISCORD_TOKEN alebo None, ak chyba. Bot token pouzije na prihlasenie.
load_dotenv()

# Ziskame prihlasovaci token bota.
TOKEN = os.getenv("DISCORD_TOKEN")

# Gateway intents urcuju, ake udalosti a udaje dostane bot. message_content spristupnuje text
# spravy, z ktoreho commands.Bot rozpozna prefix a argumenty.
# Tento intent potrebuje povolenie aj v nastaveni aplikacie na Discorde.
intents = discord.Intents.default()
intents.message_content = True

# Vytvorime objekt Discord bota.
# Prefix ! znamena, ze prikazy budu zacinat vykricnikom.
bot = commands.Bot(
    command_prefix="!",
    intents=intents,
)

# Nazvy znecistujucich latok pre Discord spravy.
POLLUTANT_NAMES = {
    "pm25": "PM2.5",
    "pm10": "PM10",
    "no2": "NO₂",
    "o3": "O₃"
}



# Jedna instancia AirQualityApp obsluhuje vsetky prikazy. Dataset a modely sa nacitaju pri
# nacitani modulu pred spustenim bot.run.
# Chyba pri nacitani teda ukonci start este pred pripojenim.
app = AirQualityApp()

# Nacitame historicke merania.
app.load_data()

# Nacitame ulozene modely aj konfiguracie, ktore !predikcia pouzije pre format vstupu a
# zobrazenie nazvu modelu.
# potrebovat pre prikaz !predikcia.
app.load_models()


@bot.event
async def on_ready():
    """
    Spusti sa po uspesnom pripojeni bota k Discordu.

    Dekorator bot.event registruje korutinu podla nazvu udalosti. Discord ju zavola po
    priprave klienta. Pri opatovnom pripojeni sa moze spustit znova.
    """

    print("=== AirQuality AI - Discord bot ===")
    print(f"Bot je prihlaseny ako: {bot.user}")
    print("Bot je pripraveny prijimat prikazy.")


@bot.command(name="pomoc")
async def pomoc(ctx):
    """
    Zobrazi dostupne prikazy aplikacie.

    Dekorator bot.command registruje funkciu pod zadanym menom. ctx obsahuje kontext prikazu,
    napriklad cielovy kanal. Funkcia async vytvara korutinu. await pri ctx.send umozni cyklu
    udalosti spracuvat dalsiu pracu, kym sietove odoslanie caka na odpoved.
    """

    message = (
        "**AirQuality AI - Dostupne prikazy**\n\n"
        "`!pomoc` - Zoznam prikazov\n"
        "`!stav` - Posledne dostupne merania\n"
        "`!graf` - Historicky graf znecistenia\n"
        "`!statistiky` - Statisticka analyza\n"
        "`!predikcia` - Predikcia PM2.5\n\n"
        "Poznamka: Bot pracuje s historickymi datami "
        "za roky 2021-2025."
    )

    # Odosleme spravu do Discord kanala.
    await ctx.send(message)


@bot.command(name="stav")
async def stav(ctx):
    """
    Zobrazi posledne dostupne historicke merania.

    ctx urcuje, kam odoslat spravu. Prikaz pyta od aplikacie poslednu znamu hodnotu kazdej
    latky a zobrazi jej cas. Embed sklada nadpis, opis a polia, ktore Discord formatuje ako
    jeden strukturovany blok.
    """

    # Ziskame posledne platne merania.
    latest = app.get_latest_measurements()

    # Pripravime Discord embed spravu.
    embed = discord.Embed(
        title="AirQuality AI - Stav ovzdusia",
        description=(
            "Stanica: Praha 4 - Libus\n"
            "Historicke merania (nie realny cas)"
        ),
        color=discord.Color.blue()
    )

    # Prejdeme jednotlive znecistujuce latky.
    for pollutant, measurement in latest.items():

        # Ak latka nema platne meranie.
        if measurement is None:
            value = "Nedostupne"
        else:
            # Ziskame koncentraciu a cas merania.
            concentration = measurement["value"]
            measurement_time = measurement["datetime"]

            # Pripravime text pre konkretnu latku.
            value = (
                f"{concentration:.2f} µg/m³\n"
                f"Cas: {measurement_time:%d.%m.%Y %H:%M} UTC"
            )

        # Pridame latku do embed spravy.
        embed.add_field(
            name=POLLUTANT_NAMES[pollutant],
            value=value,
            inline=False
        )

    # Odosleme spravu na Discord.
    await ctx.send(embed=embed)


@bot.command(name="graf")
async def graf(
    ctx,
    pollutant: str,
    start_date: str,
    end_date: str
):
    """
    Vytvori a odosle historicky graf vybranej latky.

    Priklad:
    !graf pm25 2025-01-01 2025-01-07

    pollutant vybera latku a start_date a end_date vymedzuju zahrnute dni. Aplikacia overi
    datumy, rozsah aj dostupnost. ctx.send posle popis spolu s obrazkovou prilohou. Hodnoty
    spracovane aplikaciou mozu vyvolat ValueError s textom pre pouzivatela.
    """

    # Upravime nazov latky na male pismena.
    pollutant = pollutant.lower()

    # Pripravime prazdnu premennu pre obrazok.
    fig = None

    try:
        # Vytvorime graf pomocou hlavnej aplikacie.
        fig = app.create_history_graph(
            pollutant,
            start_date,
            end_date
        )

        # Vytvorime subor v operacnej pamati.
        # Graf nemusime ukladat na disk.
        with BytesIO() as image_buffer:

            # Zapiseme obrazok vo formate PNG.
            fig.savefig(
                image_buffer,
                format="png",
                dpi=150
            )

            # Po zapise je kurzor na konci BytesIO. seek(0) vrati kurzor na zaciatok PNG pred
            # odoslanim. await prebehne vnutri with, aby prud zostal otvoreny pocas citania
            # prilohy.
            image_buffer.seek(0)

            # Vytvorime Discord prilohu.
            file = discord.File(
                image_buffer,
                filename=f"graf_{pollutant}.png"
            )

            # Odosleme graf do Discord kanala.
            await ctx.send(
                content=(
                    f"**Historicky graf {pollutant.upper()}**\n"
                    f"Obdobie: {start_date} - {end_date}\n"
                    "Stanica: Praha 4 - Libus\n"
                    "Zdroj: historicke data CHMU"
                ),
                file=file
            )

    except ValueError as error:
        # Spracujeme neplatnu latku alebo datum.
        await ctx.send(f"Chyba: {error}")

    finally:
        # finally prebehne aj pri vynimke z ulozenia alebo odoslania. Ked sa podarilo
        # priradit figuru, plt.close ju odregistruje z Matplotlib a umozni uvolnit zdroje.
        if fig is not None:
            plt.close(fig)


@bot.command(name="statistiky")
async def statistiky(
    ctx,
    pollutant: str,
    start_date: str,
    end_date: str
):
    """
    Zobrazi statistiky vybranej znecistujucej latky.

    Priklad:
    !statistiky pm25 2025-01-01 2025-01-31

    pollutant sa normalizuje na male pismena. Datumove retazce dostane AirQualityApp, ktora
    vrati statistiky z platnych merani alebo vyvola ValueError. ctx.send doruci embed alebo
    text tejto chyby.
    """

    # Upravime nazov latky na male pismena.
    pollutant = pollutant.lower()

    try:
        # Ziskame statistiky pomocou AirQualityApp.
        stats = app.get_statistics(
            pollutant,
            start_date,
            end_date
        )

        # Vytvorime prehladnu Discord spravu.
        embed = discord.Embed(
            title=(
                f"AirQuality AI - Statistiky "
                f"{POLLUTANT_NAMES[pollutant]}"
            ),
            description=(
                "Stanica: Praha 4 - Libus\n"
                f"Obdobie: {start_date} - {end_date}\n"
                "Zdroj: historicke data CHMU"
            ),
            color=discord.Color.green()
        )

        # Pridame pocet platnych merani.
        embed.add_field(
            name="Pocet merani",
            value=str(stats["count"]),
            inline=False
        )

        # Pridame statisticke ukazovatele.
        measurements = {
            "Priemer": stats["mean"],
            "Median": stats["median"],
            "Minimum": stats["min"],
            "Maximum": stats["max"],
            "Smerodajna odchylka": stats["std"]
        }

        # Vsetky statistiky zobrazime pod sebou.
        # Nazvy sa nebudu zalamovat do uzkych stlpcov.
        for name, value in measurements.items():
            embed.add_field(
                name=name,
                value=f"{value:.2f} µg/m³",
                inline=False
            )


        # Odosleme statistiky do Discordu.
        await ctx.send(embed=embed)

    except ValueError as error:
        # Spracujeme nespravnu latku alebo datum.
        await ctx.send(f"Chyba: {error}")


@bot.command(name="predikcia")
async def predikcia(ctx, horizon: int):
    """
    Zobrazi predikciu koncentracie PM2.5.

    Podporovane horizonty: 1, 6 a 24 hodin.

    Priklad:
    !predikcia 6

    Anotacia horizon: int umozni discord.py prevod argumentu na cele cislo pred zavolanim
    korutiny. AirQualityApp vyberie model pre tento horizont, vypocita predpoved od poslednej
    platnej PM2.5 a vrati jej casy. Embed zobrazi vysledok a nazov modelu z model_info.
    """

    try:
        # Ziskame predikciu z hlavnej aplikacie.
        result = app.predict_pm25(horizon)

        # Ziskame jednotlive hodnoty.
        prediction = result["prediction"]
        source_time = result["source_datetime"]
        target_time = result["target_datetime"]

        # Ziskame nazov modelu z jeho konfiguracie.
        model_name = app.model_info[horizon]["name"]

        # Vytvorime prehladnu Discord spravu.
        embed = discord.Embed(
            title=f"AirQuality AI - Predikcia PM2.5 ({horizon}h)",
            description=(
                "Stanica: Praha 4 - Libus\n"
                "Predikcia na zaklade historickych merani"
            ),
            color=discord.Color.blue()
        )

        # Pridame predikovanu koncentraciu.
        embed.add_field(
            name="Predikovana koncentracia",
            value=f"**{prediction:.2f} µg/m³**",
            inline=False
        )

        # Cas posledneho vstupneho merania.
        embed.add_field(
            name="Cas vstupnych merani",
            value=f"{source_time:%d.%m.%Y %H:%M} UTC",
            inline=False
        )

        # Cas, pre ktory plati predikcia.
        embed.add_field(
            name="Cas predikcie",
            value=f"{target_time:%d.%m.%Y %H:%M} UTC",
            inline=False
        )

        # Informacie o pouzitom modeli.
        embed.add_field(
            name="Pouzity model",
            value=model_name,
            inline=False
        )

        # Upozornenie na historicke data.
        embed.set_footer(
            text=(
                "Demonstracna predikcia z historickych dat "
                "CHMU za roky 2021-2025."
            )
        )

        # Odosleme vysledok na Discord.
        await ctx.send(embed=embed)

    except ValueError as error:
        # Napriklad nepodporovany horizont.
        await ctx.send(f"Chyba: {error}")



def main():
    """
    Spusti Discord bota.

    Kontrola TOKEN ukonci spustenie cez ValueError, ked hodnota chyba alebo je prazdna.
    bot.run riadi cyklus udalosti a pripojenie. Registracie dekoratorov su hotove pred
    vstupom do tejto funkcie.
    """

    # Skontrolujeme, ci bol token nacitany.
    if not TOKEN:
        raise ValueError(
            "DISCORD_TOKEN nie je nastaveny v subore .env."
        )

    # Pripojime bota k Discordu.
    bot.run(TOKEN)


@bot.event
async def on_command_error(ctx, error):
    """
    Spracuje chyby pri zadavani Discord prikazov.

    Prijima kontext ctx a objekt error z Discord kniznice. Chybajuci argument dostane priklad
    daneho prikazu. Chybny prevod typu alebo neznamy prikaz maju samostatne vetvy. Ostatne
    chyby sa vypisu v terminali a kanal dostane vseobecne hlasenie.
    """

    # Ak pouzivatel nezada povinny parameter.
    if isinstance(error, commands.MissingRequiredArgument):

        # Navody pre jednotlive prikazy.
        examples = {
            "graf": "!graf pm25 2025-01-01 2025-01-07",
            "statistiky": "!statistiky pm25 2025-01-01 2025-01-31",
            "predikcia": "!predikcia 6"
        }

        # Ziskame nazov zadaneho prikazu.
        command_name = ctx.command.name

        # Najdeme spravny priklad pouzitia.
        example = examples.get(command_name)

        await ctx.send(
            "Chyba: Chybaju povinne parametre.\n"
            f"Spravne pouzitie: `{example}`"
        )

    # Ak ma parameter nespravny datovy typ.
    elif isinstance(error, commands.BadArgument):

        await ctx.send(
            "Chyba: Nespravny typ parametra.\n"
            "Priklad: `!predikcia 6`\n"
            "Podporovane horizonty: 1, 6, 24."
        )

    # Ak pouzivatel zada neexistujuci prikaz.
    elif isinstance(error, commands.CommandNotFound):

        await ctx.send(
            "Neznamy prikaz. Pouzi `!pomoc` "
            "pre zoznam dostupnych prikazov."
        )

    # Ostatne neocakavane chyby.
    else:

        # Chybu vypiseme do terminalu.
        print(f"Chyba Discord prikazu: {error!r}")

        # Pouzivatela informujeme bez technickych detailov.
        await ctx.send(
            "Pri vykonavani prikazu nastala chyba."
        )


# Pri priamom spusteni sa spusti bot.run cez main. Pri importe sa vykona inicializacia modulu
# vratane nacitania dat a registracie prikazov.
if __name__ == "__main__":
    main()
