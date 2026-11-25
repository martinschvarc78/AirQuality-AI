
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
    """

    def evaluate(
        self,
        y_true,
        y_pred
    ) -> dict:
        """
        Vypocita MAE, RMSE a R2.

        y_true: Skutocne hodnoty koncentracie.
        y_pred: Predikovane hodnoty koncentracie.
        """

        # Priemerna absolutna chyba.
        mae = mean_absolute_error(y_true, y_pred)

        # Odmocnina z priemernej stvorcovej chyby.
        rmse = np.sqrt(
            mean_squared_error(y_true, y_pred)
        )

        # Koeficient determinacie.
        r2 = r2_score(y_true, y_pred)

        # Vratime metriky v slovniku.
        return {
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        }
