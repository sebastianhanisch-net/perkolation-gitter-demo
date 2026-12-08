"""Exakte Aufzählung kleiner Gitter: alle Zellmengen und alle Kantenmengen, vektorisiert mit Bitmasken.

Jede Menge ist eine Zahl (Bit i = Zelle i, Zeile für Zeile). Das Spannen von oben nach unten wird für alle Mengen zugleich durch Auffüllen
berechnet (Bitoperationen auf einem numpy-Feld). Daraus folgen die Zahlen N(k) der spannenden Mengen mit k Zellen, der Erwartungswert von k*
in exakten Brüchen und die Dualität zwischen 4er- und 8er-Nachbarschaft: ein Zellensatz spannt (4er, oben-unten) genau dann, wenn das Komplement
nicht links-rechts spannt (8er); darum gilt auf dem Quadrat N4(k) = C(N, k) - M8(N - k) und E[k*_4] + E[k*_8] = N + 1."""

import math
from fractions import Fraction

import numpy as np

GRENZE_ZELLEN = 20  # 2^20 Mengen höchstens (4 x 4 sind 65 536; die App lässt höchstens 4 x 4 zu)
GRENZE_KANTEN = 18


def _popcount(x: np.ndarray, bits: int) -> np.ndarray:
    z = np.zeros(x.shape, dtype=np.int64)
    for b in range(bits):
        z += ((x >> np.uint64(b)) & np.uint64(1)).astype(np.int64)
    return z


def spannende_zellmengen(R: int, C: int, acht: bool) -> np.ndarray:
    """Für alle 2^(R*C) Zellmengen (als Bitmasken 0 .. 2^N - 1): spannt die Menge von der obersten zur untersten Zeile?"""
    N = R * C
    if not 1 <= N <= GRENZE_ZELLEN:
        raise ValueError(f"{R} x {C} = {N} Zellen: erlaubt sind 1 bis {GRENZE_ZELLEN}")
    one = np.uint64(1)
    voll = np.uint64((1 << N) - 1)
    col0 = np.uint64(sum(1 << (i * C) for i in range(R)))
    collast = np.uint64(sum(1 << (i * C + C - 1) for i in range(R)))
    oben = np.uint64((1 << C) - 1)
    unten = np.uint64(((1 << C) - 1) << ((R - 1) * C))
    nicht0, nichtl = ~col0, ~collast
    c = np.uint64(C)
    occ = np.arange(1 << N, dtype=np.uint64)

    def erweitere(r: np.ndarray) -> np.ndarray:
        e = ((r << one) & nicht0) | ((r >> one) & nichtl) | (r << c) | (r >> c)
        if acht:
            e |= ((r << (c + one)) & nicht0) | ((r << (c - one)) & nichtl) | ((r >> (c + one)) & nichtl) | ((r >> (c - one)) & nicht0)
        return e & voll

    erreicht = occ & oben
    while True:
        neu = erreicht | (erweitere(erreicht) & occ)
        if np.array_equal(neu, erreicht):
            break
        erreicht = neu
    return (erreicht & unten) != 0


def zaehle_spannende(R: int, C: int, acht: bool) -> list[int]:
    """N(k) für k = 0..N: wie viele der Zellmengen mit k Zellen spannen."""
    N = R * C
    sp = spannende_zellmengen(R, C, acht)
    occ = np.arange(1 << N, dtype=np.uint64)[sp]
    return np.bincount(_popcount(occ, N), minlength=N + 1).astype(int).tolist()


def erwartung_k_stern(zaehlung: list[int]) -> Fraction:
    """E[k*] exakt: Summe über k = 0..N-1 der Wahrscheinlichkeit, dass k zufällig besetzte Zellen noch nicht spannen (1 - N(k) / C(N, k))."""
    N = len(zaehlung) - 1
    return sum((1 - Fraction(zaehlung[k], math.comb(N, k)) for k in range(N)), Fraction(0))


def spannende_kantenmengen(R: int, C: int) -> np.ndarray:
    """Für alle 2^M Kantenmengen (Bit e = Kante e in der Reihenfolge von `prk_bond.KantenGitter`): spannt sie von der obersten zur untersten Knotenzeile?"""
    kanten = [(i * C + j, i * C + j + 1) for i in range(R) for j in range(C - 1)] + [(i * C + j, (i + 1) * C + j) for i in range(R - 1) for j in range(C)]
    M = len(kanten)
    n = R * C
    if not 0 <= M <= GRENZE_KANTEN or n > 63:
        raise ValueError(f"{R} x {C} Knoten haben {M} Kanten: erlaubt sind bis {GRENZE_KANTEN}")
    masken = np.arange(1 << M, dtype=np.uint64)
    erreicht = np.full(masken.shape, sum(1 << j for j in range(C)), dtype=np.uint64)
    unten = np.uint64(sum(1 << ((R - 1) * C + j) for j in range(C)))
    one = np.uint64(1)
    while True:
        alt = erreicht.copy()
        for e, (a, b) in enumerate(kanten):
            offen = (masken >> np.uint64(e)) & one
            erreicht |= (((erreicht >> np.uint64(a)) & offen) << np.uint64(b)) | (((erreicht >> np.uint64(b)) & offen) << np.uint64(a))
        if np.array_equal(alt, erreicht):
            break
    return (erreicht & unten) != 0


def zaehle_spannende_kanten(R: int, C: int) -> list[int]:
    """N(k) für k = 0..M: wie viele der Kantenmengen mit k offenen Kanten spannen."""
    sp = spannende_kantenmengen(R, C)
    M = (R * (C - 1)) + ((R - 1) * C)
    masken = np.arange(1 << M, dtype=np.uint64)[sp]
    return np.bincount(_popcount(masken, M), minlength=M + 1).astype(int).tolist()


def spannwahrscheinlichkeit(zaehlung: list[int], p: Fraction) -> Fraction:
    """Wahrscheinlichkeit, dass das Gitter spannt, wenn jedes Element unabhängig mit Wahrscheinlichkeit p besetzt (offen) ist; exakt in Brüchen."""
    M = len(zaehlung) - 1
    p = Fraction(p)
    return sum((zaehlung[k] * p**k * (1 - p) ** (M - k) for k in range(M + 1)), Fraction(0))
