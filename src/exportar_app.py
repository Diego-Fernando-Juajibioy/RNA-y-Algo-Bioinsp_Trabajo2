import joblib
import numpy as np
import pandas as pd

from comun import RAIZ
from red_numpy import RedNumpy


def main():
    origen = RAIZ / "models" / "pd_red.joblib"
    destino = RAIZ / "models" / "pd_red_app.joblib"
    paquete = joblib.load(origen)
    red = paquete["modelo"]
    paquete_app = {**paquete, "modelo": RedNumpy.desde_modelo_red(red)}
    X = paquete["preprocesador"].transform(pd.DataFrame([paquete["perfil"]])[paquete["entradas"]])
    ruido = np.random.default_rng(0).normal(0, 1, (200, X.shape[1]))
    diferencia = np.abs(red.logit(ruido) - paquete_app["modelo"].logit(ruido)).max()
    ig_torch = red.gradientes_integrados(ruido[:5], X[0])
    ig_numpy = paquete_app["modelo"].gradientes_integrados(ruido[:5], X[0])
    print(f"Diferencia máxima en el logit entre PyTorch y numpy: {diferencia:.2e}")
    print(f"Diferencia máxima en los gradientes integrados: {np.abs(ig_torch - ig_numpy).max():.2e}")
    joblib.dump(paquete_app, destino)
    print(f"Modelo para la app guardado en {destino}")


if __name__ == "__main__":
    main()
