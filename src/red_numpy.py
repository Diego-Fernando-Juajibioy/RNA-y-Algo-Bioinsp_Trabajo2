import numpy as np


def activar(u, nombre):
    if nombre == "relu":
        return np.maximum(u, 0.0)
    if nombre == "leaky_relu":
        return np.where(u > 0, u, 0.01 * u)
    return np.tanh(u)


def derivada(u, nombre):
    if nombre == "relu":
        return (u > 0).astype(u.dtype)
    if nombre == "leaky_relu":
        return np.where(u > 0, 1.0, 0.01).astype(u.dtype)
    return 1.0 - np.tanh(u) ** 2


class RedNumpy:
    def __init__(self, pesos, sesgos, activacion, hp):
        self.pesos = [np.asarray(w, dtype=np.float64) for w in pesos]
        self.sesgos = [np.asarray(b, dtype=np.float64) for b in sesgos]
        self.activacion = activacion
        self.hp = hp

    @classmethod
    def desde_modelo_red(cls, modelo_red):
        estado = modelo_red.estado
        claves = sorted({k.rsplit(".", 1)[0] for k in estado}, key=lambda k: int(k.split(".")[1]))
        pesos = [estado[k + ".weight"].numpy() for k in claves]
        sesgos = [estado[k + ".bias"].numpy() for k in claves]
        return cls(pesos, sesgos, modelo_red.hp["activacion"], modelo_red.hp)

    def _adelante(self, X):
        h, intermedios = np.atleast_2d(np.asarray(X, dtype=np.float64)), []
        for w, b in zip(self.pesos[:-1], self.sesgos[:-1]):
            u = h @ w.T + b
            intermedios.append(u)
            h = activar(u, self.activacion)
        z = h @ self.pesos[-1].T + self.sesgos[-1]
        return z[:, 0], intermedios

    def logit(self, X):
        return self._adelante(X)[0]

    def predecir(self, X):
        return 1 / (1 + np.exp(-self.logit(X)))

    def predict_proba(self, X):
        p = self.predecir(X)
        return np.column_stack([1 - p, p])

    def gradiente_logit(self, X):
        z, intermedios = self._adelante(X)
        delta = np.tile(self.pesos[-1], (len(z), 1))
        for u, w in zip(reversed(intermedios), reversed(self.pesos[:-1])):
            delta = (delta * derivada(u, self.activacion)) @ w
        return delta

    def gradientes_integrados(self, X, x0, pasos=64):
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        x0 = np.asarray(x0, dtype=np.float64)
        total = np.zeros_like(X)
        for a in (np.arange(pasos) + 0.5) / pasos:
            total += self.gradiente_logit(x0 + a * (X - x0))
        return (X - x0) * total / pasos
