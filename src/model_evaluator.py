
import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


class ModelEvaluator:
    """
    Trieda na vyhodnocovanie presnosti
    predikcnych modelov kvality ovzdusia.

    Nemeni ani netrenuje modely. Dostane skutocne a predikovane hodnoty z experimentov a
    vrati spolocne metriky aj pre baseline. Oddelenie umoznuje porovnavat rozne algoritmy
    rovnakym vypoctom bez ulozeneho stavu.
    """

    def evaluate(
        self,
        y_true,
        y_pred
    ) -> dict:
        """
        Vypocita MAE, RMSE a R2.

        MAE vyjadruje priemernú absolútnu chybu,
        RMSE viac penalizuje veľké chyby
        R² hodnotí, ako dobre model vysvetľuje variabilitu údajov.

        y_true: Skutocne hodnoty koncentracie.
        y_pred: Predikovane hodnoty koncentracie.

        Oba vstupy musia mat kompatibilny tvar a rovnake poradie, aby kazda dvojica
        zodpovedala jednej hodine. Vracia slovnik MAE, RMSE a R2. Mensie MAE a RMSE znamenaju
        mensiu chybu. Pri R2 je lepsie vyssie skore.
        """

        # MAE spriemeruje absolutne rozdiely |skutocnost - predikcia|. Vysledok ma jednotku
        # koncentracie a nula znamena zhodu v kazdom riadku.
        mae = mean_absolute_error(y_true, y_pred)

        # RMSE povysi rozdiely na druhu, spriemeruje ich a pomocou np.sqrt vrati vysledok do
        # jednotky koncentracie.
        # Stvorce zvysuju vplyv velkych omylov oproti MAE.
        rmse = np.sqrt(
            mean_squared_error(y_true, y_pred)
        )

        # Pri nekonstantnom cieli R2 odcita pomer suctu stvorcov predikcnych chyb k suctu
        # stvorcov odchylok skutocnosti od priemeru od jednotky.
        # Hodnota 1 znamena dokonalu zhodu, 0 uroven konstantnej predikcie priemerom a
        # zaporne skore horsi vysledok.
        r2 = r2_score(y_true, y_pred)

        # Vratime metriky v slovniku.
        return {
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        }
