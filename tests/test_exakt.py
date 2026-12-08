"""Aufzählung kleiner Gitter (Handbeispiele A und B des Plans), Dualität, Selbstdualität der Kantengitter, Erwartungswert gegen Zufallsprobe."""

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest

import prk_exakt as X
import prk_schwelle as W
import refs


def test_handbeispiel_a_zaehlung_3x3():
    """Von Hand (Plan, Handbeispiel A): spannende k-Mengen k = 3 bis 9 bei 4er: 3, 22, 59, 67, 36, 9, 1; bei 8er: 17, 67, 104, 81, 36, 9, 1."""
    n4 = X.zaehle_spannende(3, 3, False)
    m8 = X.zaehle_spannende(3, 3, True)
    assert n4[3:] == [3, 22, 59, 67, 36, 9, 1] and sum(n4[:3]) == 0
    assert m8[3:] == [17, 67, 104, 81, 36, 9, 1] and sum(m8[:3]) == 0


def test_zaehlung_gegen_bitmasken_referenz():
    for R, C in ((2, 3), (3, 3), (3, 2)):
        for acht in (False, True):
            soll = [0] * (R * C + 1)
            for bits in range(1 << (R * C)):
                if refs.spannt_bits(bits, R, C, acht):
                    soll[bin(bits).count("1")] += 1
            assert X.zaehle_spannende(R, C, acht) == soll


@pytest.mark.parametrize("L", [2, 3, 4])
def test_dualitaet_n4_gleich_binomial_minus_m8(L):
    """N4(k) = C(N, k) - M8(N - k) auf dem Quadrat, aus zwei getrennten Aufzählungen (4er und 8er) verglichen."""
    R = C = L
    N = R * C
    n4, m8 = X.zaehle_spannende(R, C, False), X.zaehle_spannende(R, C, True)
    assert all(n4[k] == math.comb(N, k) - m8[N - k] for k in range(N + 1))


def test_erwartung_von_hand_3x3_und_4x4():
    """E[k*] = 116/21 (3 x 3, 4er); 4 x 4: 78527/8190 (Plan); die Summe von 4er und 8er ist N + 1 exakt (Dualität)."""
    assert X.erwartung_k_stern(X.zaehle_spannende(3, 3, False)) == Fraction(116, 21)
    assert X.erwartung_k_stern(X.zaehle_spannende(4, 4, False)) == Fraction(78527, 8190)
    for L in (2, 3, 4):
        e4 = X.erwartung_k_stern(X.zaehle_spannende(L, L, False))
        e8 = X.erwartung_k_stern(X.zaehle_spannende(L, L, True))
        assert e4 + e8 == L * L + 1


def test_erwartung_gegen_zufallsprobe():
    """E[u*] = E[k*] / (N + 1): der exakte Wert liegt innerhalb von 4 Standardfehlern der Zufallsprobe (20 000 Läufe, 3 x 3)."""
    ks, us = W.laeufe(3, 20000, 123)
    soll_u = float(X.erwartung_k_stern(X.zaehle_spannende(3, 3, False))) / 10
    assert abs(us.mean() - soll_u) < 4 * W.standardfehler(us)
    assert abs(ks.mean() - 116 / 21) < 4 * W.standardfehler(ks)


def test_kanten_selbstdual_haelfte_exakt():
    """R x (R - 1) Knoten: bei p = 1/2 spannt genau die Hälfte aller Kantenmengen (exakt); R x R nicht."""
    for R, C in ((2, 1), (3, 2), (4, 3)):
        z = X.zaehle_spannende_kanten(R, C)
        assert X.spannwahrscheinlichkeit(z, Fraction(1, 2)) == Fraction(1, 2), (R, C)
        M = len(z) - 1
        assert all(z[k] + z[M - k] == math.comb(M, k) for k in range(M + 1))
    for R in (2, 3):
        z = X.zaehle_spannende_kanten(R, R)
        assert X.spannwahrscheinlichkeit(z, Fraction(1, 2)) != Fraction(1, 2)


def test_kanten_3x3_von_hand():
    """3 x 3 Knoten, 12 Kanten, 4096 Mengen: es spannen 2752 (= 43/64) bei p = 1/2; ab 2 offenen Kanten kann ein Pfad entstehen."""
    z = X.zaehle_spannende_kanten(3, 3)
    assert sum(z) == 2752 and sum(z) / 4096 == 43 / 64
    assert z[0] == z[1] == 0 and z[2] == 3  # zwei Kanten spannen nur, wenn sie eine ganze Spalte durchlaufen: drei Spalten, drei Mengen


def test_kanten_gegen_breitensuche_aller_mengen():
    """Alle 2^7 Kantenmengen auf 2 x 3 Knoten gegen eine einfache Wegsuche."""
    R, C = 2, 3
    kanten = [(i * C + j, i * C + j + 1) for i in range(R) for j in range(C - 1)] + [(i * C + j, (i + 1) * C + j) for i in range(R - 1) for j in range(C)]
    sp = X.spannende_kantenmengen(R, C)
    for maske in range(1 << len(kanten)):
        uf = refs.UF(R * C)
        for e, (a, b) in enumerate(kanten):
            if maske >> e & 1:
                uf.union(a, b)
        soll = any(uf.find(a) == uf.find(R * C - C + b) for a in range(C) for b in range(C))
        assert bool(sp[maske]) == soll, maske


def test_spannwahrscheinlichkeit_randfaelle():
    z = X.zaehle_spannende(3, 3, False)
    assert X.spannwahrscheinlichkeit(z, 0) == 0 and X.spannwahrscheinlichkeit(z, 1) == 1
    p = Fraction(3, 5)
    assert X.spannwahrscheinlichkeit(z, p) == sum(z[k] * p**k * (1 - p) ** (9 - k) for k in range(10))
    assert list(itertools.accumulate(z))[-1] == sum(z)


def test_zu_grosse_faelle_werden_abgelehnt():
    with pytest.raises(ValueError):
        X.spannende_kantenmengen(6, 6)
