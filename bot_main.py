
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


# Nacitame premenne zo suboru .env.
load_dotenv()

# Ziskame prihlasovaci token bota.
TOKEN = os.getenv("DISCORD_TOKEN")

# Zapneme opravnenia potrebne pre textove prikazy.
intents = discord.Intents.default()
intents.message_content = True

# Vytvorime objekt Discord bota.
# Prefix ! znamena, ze prikazy budu zacinat vykricnikom.
bot = commands.Bot(
    command_prefix="!",
    intents=intents
)


# Vytvorime hlavny objekt aplikacie.
app = AirQualityApp()

# Nacitame historicke merania.
app.load_data()

# Zatial nacitame aj modely, ktore budeme
# potrebovat pre prikaz !predikcia.
app.load_models()


@bot.event
async def on_ready():
    """
    Spusti sa po uspesnom pripojeni bota k Discordu.
    """

    print("=== AirQuality AI - Discord bot ===")
    print(f"Bot je prihlaseny ako: {bot.user}")
    print("Bot je pripraveny prijimat prikazy.")


@bot.command(name="pomoc")
async def pomoc(ctx):
    """
    Zobrazi dostupne prikazy aplikacie.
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
            name=pollutant.upper(),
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

            # Presunieme poziciu na zaciatok suboru.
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
        # Po pouziti zavrieme matplotlib obrazok.
        if fig is not None:
            plt.close(fig)



def main():
    """
    Spusti Discord bota.
    """

    # Skontrolujeme, ci bol token nacitany.
    if not TOKEN:
        raise ValueError(
            "DISCORD_TOKEN nie je nastaveny v subore .env."
        )

    # Pripojime bota k Discordu.
    bot.run(TOKEN)


if __name__ == "__main__":
    main()
