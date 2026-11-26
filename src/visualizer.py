
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from pathlib import Path


class Visualizer:
    """
    Trieda na vizualizaciu merani kvality ovzdusia.
    """

    def __init__(self):
        """
        Inicializacia objektu Visualizer.
        """
        pass

    def plot_history(
        self,
        data: pd.DataFrame,
        start_date: str,
        end_date: str
    ) -> Figure:
        """
        Vytvori graf historickych merani PM2.5 a PM10
        pre zadane obdobie.
        """

        # Prevedieme zadane datumy do UTC.
        start = pd.Timestamp(start_date, tz="UTC")
        end = pd.Timestamp(end_date, tz="UTC")

        # Vyberieme merania v danom intervale.
        selected = data[
            (data["datetime"] >= start) &
            (data["datetime"] < end)
        ]

        # Vytvorime obrazok a suradnicove osi.
        fig, ax = plt.subplots(figsize=(12, 5))

        # Vykreslime priebeh PM2.5.
        ax.plot(
            selected["datetime"],
            selected["pm25"],
            label="PM2.5",
            linewidth=1
        )

        # Vykreslime priebeh PM10.
        ax.plot(
            selected["datetime"],
            selected["pm10"],
            label="PM10",
            linewidth=1
        )

        # Nastavime nazov a popisy osi.
        ax.set_title("Historicke merania kvality ovzdusia")
        ax.set_xlabel("Datum a cas (UTC)")
        ax.set_ylabel("Koncentracia (µg/m³)")

        # Zobrazime legendu a mriezku.
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Upravime rozlozenie grafu.
        fig.tight_layout()

        # Vratime vytvoreny graf.
        return fig

    def save_graph(
        self,
        fig: Figure,
        filename: str
    ) -> None:
        """
        Ulozi vytvoreny graf do suboru PNG.
        """

        # Vytvorime cestu k vystupnemu priecinku.
        output_folder = Path("outputs/graphs")

        # Vytvorime priecinok, ak este neexistuje.
        output_folder.mkdir(
            parents=True,
            exist_ok=True
        )

        # Zostavime cestu k vystupnemu suboru.
        output_path = output_folder / filename

        # Ulozime graf do PNG s rozlisenim 150 DPI.
        fig.savefig(
            output_path,
            dpi=150,
            bbox_inches="tight"
        )

        # Vypiseme potvrdenie.
        print(f"Graf bol ulozeny do: {output_path}")


    def plot_all_pollutants(
        self,
        data: pd.DataFrame,
        start_date: str,
        end_date: str
    ) -> Figure:
        """
        Vytvori styri grafy koncentracii jednotlivych
        znecistujucich latok za vybrane obdobie.
        """

        # Prevedieme datumy na casove znacky UTC.
        start = pd.Timestamp(start_date, tz="UTC")
        end = pd.Timestamp(end_date, tz="UTC")

        # Vyberieme merania v pozadovanom obdobi.
        selected = data[
            (data["datetime"] >= start) &
            (data["datetime"] < end)
        ]

        # Definujeme analyzovane veliciny.
        pollutants = {
            "pm25": "PM2.5",
            "pm10": "PM10",
            "no2": "NO2",
            "o3": "O3"
        }

        # Vytvorime styri grafy pod sebou.
        fig, axes = plt.subplots(
            nrows=4,
            ncols=1,
            figsize=(12, 10),
            sharex=True
        )

        # Prejdeme jednotlive veliciny a osi.
        for ax, (column, name) in zip(
            axes, pollutants.items()
        ):

            # Vykreslime koncentracie danej latky.
            ax.plot(
                selected["datetime"],
                selected[column],
                linewidth=1,
                label=name
            )

            # Nastavime popisy a mriezku.
            ax.set_ylabel("µg/m³")
            ax.set_title(name)
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right")

        # Spolocny popis casovej osi.
        axes[-1].set_xlabel("Datum a cas (UTC)")

        # Nazov celeho obrazka.
        fig.suptitle(
            "Kvalita ovzdusia - Praha 4 Libus",
            fontsize=14
        )

        # Upravime rozlozenie grafov.
        fig.tight_layout()

        return fig


    def plot_correlation(
        self,
        correlation_matrix: pd.DataFrame
    ) -> Figure:
        """
        Vytvori farebnu korelacnu maticu.
        """

        # Vytvorime obrazok a suradnicove osi.
        fig, ax = plt.subplots(figsize=(7, 6))

        # Vykreslime farebnu maticu.
        image = ax.imshow(
            correlation_matrix,
            cmap="coolwarm",
            vmin=-1,
            vmax=1
        )

        # Ziskame nazvy jednotlivych velicin.
        labels = correlation_matrix.columns

        # Nastavime pozicie a nazvy na osiach.
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))

        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)

        # Do kazdej bunky zapiseme hodnotu korelacie.
        for i in range(len(labels)):
            for j in range(len(labels)):

                value = correlation_matrix.iloc[i, j]

                ax.text(
                    j, i,
                    f"{value:.3f}",
                    ha="center",
                    va="center"
                )

        # Pridame farebnu stupnicu.
        fig.colorbar(
            image,
            ax=ax,
            label="Pearsonova korelacia"
        )

        # Nastavime nazov grafu.
        ax.set_title("Korelacna matica kvality ovzdusia")

        # Upravime rozlozenie.
        fig.tight_layout()

        return fig


    def plot_predictions(
        self,
        times,
        y_true,
        y_pred,
        title: str
    ) -> Figure:
        """
        Porovna skutocne a predikovane koncentracie PM2.5.
        """

        # Vytvorime obrazok a suradnicove osi.
        fig, ax = plt.subplots(figsize=(12, 5))

        # Vykreslime skutocne koncentracie.
        ax.plot(
            times,
            y_true,
            label="Skutocna PM2.5",
            linewidth=1.5
        )

        # Vykreslime predikovane koncentracie.
        ax.plot(
            times,
            y_pred,
            label="Predikovana PM2.5",
            linewidth=1.2,
            linestyle="--"
        )

        # Nastavime popisy a nazov grafu.
        ax.set_title(title)
        ax.set_xlabel("Datum a cas (UTC)")
        ax.set_ylabel("PM2.5 (µg/m³)")

        # Pridame legendu a mriezku.
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Upravime rozlozenie.
        fig.tight_layout()

        return fig

    def plot_mutual_information(
        self,
        mi_table: pd.DataFrame
    ) -> Figure:
        """
        Vytvori graf Mutual Information
        pre rozne predikcne horizonty.
        """

        # Vytvorime obrazok a suradnicove osi.
        fig, ax = plt.subplots(figsize=(12, 6))

        # Zoradime atributy podla MI pri 1h.
        mi_table = mi_table.sort_values(
            by="1h",
            ascending=True
        )

        # Vykreslime hodnoty pre vsetky horizonty.
        mi_table.plot(
            kind="barh",
            ax=ax,
            width=0.8
        )

        # Nastavime popisy grafu.
        ax.set_title(
            "Mutual Information - predikcia PM2.5"
        )
        ax.set_xlabel("Mutual Information")
        ax.set_ylabel("Vstupne atributy")

        # Pridame mriezku.
        ax.grid(
            axis="x",
            alpha=0.3
        )

        # Upravime rozlozenie.
        fig.tight_layout()

        return fig


    def plot_pollutant(self,history: pd.DataFrame,
        pollutant: str) -> Figure:
        """
        Vytvori graf historickeho priebehu
        jednej znecistujucej latky.
        """

        # Vytvorime obrazok.
        fig, ax = plt.subplots(figsize=(12, 5))

        # Vykreslime vybranu latku.
        ax.plot(
            history["datetime"],
            history[pollutant],
            label=pollutant.upper(),
            linewidth=1.5
        )

        # Nastavime nazov a popisy.
        ax.set_title(
            f"Historicky priebeh {pollutant.upper()}"
        )
        ax.set_xlabel("Datum a cas (UTC)")
        ax.set_ylabel("Koncentracia (µg/m³)")

        # Pridame legendu a mriezku.
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Upravime rozlozenie.
        fig.tight_layout()

        return fig

