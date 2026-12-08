"""Zellen-Perkolation: Rangregel, Schwellenwert u*, Spannanteil.

Jede Zelle bekommt eine gleichverteilte Zufallszahl u. Bei der Wahrscheinlichkeit p ist die Zelle besetzt, wenn u <= p; so gehört zu einem
Lauf (einem Zufallsgitter) die ganze Folge der Gitter für alle p auf einmal. Zwei Messregeln für „ab wann spannt der Lauf“:

* **Schwellenwert u\\*:** der kleinste Wert u, bei dem die Zellen mit Zahl <= u spannen (oben nach unten). „Spannt bei p“ gilt genau dann, wenn u\\* <= p.
* **Rangregel k\\*/N:** die Zellen in der Reihenfolge ihrer Zahlen besetzen; k\\* ist die kleinste Zellzahl, mit der das Gitter spannt, der Messwert k\\*/N.

Beide Regeln werden getrennt geführt: Mittel und Streuung unterscheiden sich bei kleinem L (E[u\\*] = E[k\\*]/(N + 1))."""

import numpy as np

import prk_cluster as K
import prk_strom as S


def rang_gitter(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rang jeder Zelle in der Reihenfolge der Zufallszahlen (0 = kleinste Zahl; bei Gleichstand der kleinere Zellindex) und die Reihenfolge selbst."""
    flach = np.asarray(u, dtype=float).ravel()
    reihenfolge = np.argsort(flach, kind="stable")
    rang = np.empty(flach.size, dtype=np.int64)
    rang[reihenfolge] = np.arange(flach.size)
    return rang.reshape(np.asarray(u).shape), reihenfolge


def erste_wahr(test, lo: int, hi: int) -> int:
    """Kleinstes k in [lo, hi] mit test(k) wahr; test muss in k monoton sein (falsch ... falsch wahr ... wahr), test(hi) wird als wahr angenommen."""
    while lo < hi:
        mitte = (lo + hi) // 2
        if test(mitte):
            hi = mitte
        else:
            lo = mitte + 1
    return lo


def kritisch(u: np.ndarray, acht: bool = False) -> tuple[int, float]:
    """(k*, u*) eines Zufallsgitters u (Form R x C) für das Spannen von der obersten zur untersten Zeile.

    k* ist die kleinste Zahl besetzter Zellen (in der Reihenfolge der Zufallszahlen), bei der das Gitter spannt; u* ist die Zufallszahl der k*-ten Zelle."""
    u = np.asarray(u, dtype=float)
    R, C = u.shape
    rang, reihenfolge = rang_gitter(u)
    k = erste_wahr(lambda m: K.spannt_oben_unten(rang < m, acht), R, R * C)
    return k, float(u.ravel()[reihenfolge[k - 1]])


def zufallsgitter(seed: int, lauf: int, R: int, C: int) -> np.ndarray:
    """Zufallszahlen des Laufs Nummer `lauf` (ab 0) zum Zufalls-Seed: der Zählerbereich lauf*R*C+1 bis (lauf+1)*R*C, die Läufe überlappen nicht."""
    return S.lauf_strom(seed, lauf, R * C).random(R * C).reshape(R, C)


def laeufe(L: int, anzahl: int, seed: int, acht: bool = False, erster: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """k* und u* für `anzahl` Läufe auf dem Gitter L x L (Läufe `erster` bis `erster + anzahl - 1` des Zufalls-Seeds)."""
    ks = np.empty(anzahl)
    us = np.empty(anzahl)
    for r in range(anzahl):
        k, us[r] = kritisch(zufallsgitter(seed, erster + r, L, L), acht)
        ks[r] = k
    return ks, us


def spannanteil(u_stern: np.ndarray, p: float) -> float:
    """Anteil der Läufe, die bei der Wahrscheinlichkeit p spannen (u* <= p)."""
    u_stern = np.asarray(u_stern)
    return float(np.mean(u_stern <= p)) if u_stern.size else float("nan")


def standardfehler(x) -> float:
    """Standardfehler des Mittels, Läufe als unabhängig angenommen (ddof = 1); mit weniger als zwei Werten nicht definiert."""
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        return float("nan")
    return float(x.std(ddof=1) / np.sqrt(x.size))


def besetzt(u: np.ndarray, p: float) -> np.ndarray:
    """Besetzungsmaske bei der Wahrscheinlichkeit p: Zellen mit u <= p."""
    return np.asarray(u) <= p
