"""Orakel-Test perkolation-gitter-demo: unabhängige Rechenwege gegen die Kerneinheiten (Definition neu bestimmt, nicht dieselbe Funktion zweimal).

Orakel (Rechenwege, die die Demo nicht benutzt):
* Spannen: Auffüllen mit Bitoperationen auf Python-Ganzzahlen (`refs.spannt_bits`) und Union-Find mit Wegsuche über virtuelle Randknoten statt scipy-Etiketten;
* k* und u*: Zelle für Zelle besetzen (Union-Find), nicht Binärsuche über Etiketten;
* Spannwahrscheinlichkeit kleiner Gitter: Summe über ALLE Mengen mit dem Gewicht p^k (1 - p)^(N - k), gegen die Häufigkeit der Zufallsläufe (u* <= p);
* Kanten: Aufzählung aller Kantenmengen gegen die Läufe; selbstduale Gitter bei p = 1/2;
* Waldbrand A: Brandgröße gegen Flutfüllung, Zufallsprobe gegen die exakte Markow-Kette (tests/test_brand.py); Front gegen Breitensuche (tests/test_front.py).
Dazu die Handwerte des Plans (Handbeispiele A bis E). Die Orakel selbst sind an den Handwerten geprüft (Zählungen 3, 22, 59, ...), nicht nur an der Demo."""

import math
from fractions import Fraction

import numpy as np
import pytest

import prk_bond as B
import prk_cluster as K
import prk_exakt as X
import prk_schwelle as W
import refs


def test_spannen_alle_arten_gegen_bitmasken_und_union_find():
    rng = np.random.default_rng(101)
    for _ in range(400):
        R, C = int(rng.integers(2, 6)), int(rng.integers(2, 6))
        occ = rng.random((R, C)) < rng.choice([0.35, 0.5, 0.65])
        bits = sum(1 << (i * C + j) for i in range(R) for j in range(C) if occ[i, j])
        for acht in (False, True):
            assert K.spannt_oben_unten(occ, acht) == refs.spannt_bits(bits, R, C, acht)
            u = np.where(occ, 0.1, 0.9)  # Zahlen: besetzte Zellen zuerst; k* <= Zahl der besetzten, wenn es spannt
            spannt_ref = refs.spannt_bits(bits, R, C, acht)
            k, _ = W.kritisch(u + 1e-6 * np.arange(R * C).reshape(R, C), acht)
            assert (k <= occ.sum()) == spannt_ref


def test_k_stern_gegen_besetzen_zelle_fuer_zelle():
    rng = np.random.default_rng(102)
    for acht in (False, True):
        for _ in range(120):
            u = rng.random((int(rng.integers(2, 8)), int(rng.integers(2, 8))))
            assert W.kritisch(u, acht) == refs.rang_zelle_fuer_zelle(u.tolist(), acht)


@pytest.mark.parametrize("acht", [False, True])
def test_spannwahrscheinlichkeit_3x3_aus_allen_mengen_gegen_die_laeufe(acht):
    """P(spannt bei p) aus der Summe über alle 512 Mengen (Bitmasken) gegen den Anteil der Läufe mit u* <= p (20 000 Läufe, 4 Standardfehler)."""
    p = Fraction(1, 2) if acht else Fraction(3, 5)
    exakt = sum(p ** bin(m).count("1") * (1 - p) ** (9 - bin(m).count("1")) for m in range(512) if refs.spannt_bits(m, 3, 3, acht))
    _, us = W.laeufe(3, 20000, 3 + int(acht), acht=acht)
    anteil = float(np.mean(us <= float(p)))
    assert abs(anteil - float(exakt)) < 4 * math.sqrt(float(exakt) * (1 - float(exakt)) / 20000)


def test_spannwahrscheinlichkeit_kanten_gegen_die_laeufe():
    """3 x 3 Knoten bei p = 1/2: 43/64 aller Kantenmengen spannen (Aufzählung); die Läufe liefern u* <= 1/2 in diesem Anteil (8000 Läufe)."""
    z = X.zaehle_spannende_kanten(3, 3)
    exakt = X.spannwahrscheinlichkeit(z, Fraction(1, 2))
    assert exakt == Fraction(43, 64)
    _, us = B.laeufe_kritisch(B.KantenGitter(3, 3), 8000, 8)
    p = float(exakt)
    assert abs(np.mean(us <= 0.5) - p) < 4 * math.sqrt(p * (1 - p) / 8000)


def test_selbstduale_kantengitter_haelfte_exakt_und_in_der_zufallsprobe():
    for R, C in ((3, 2), (4, 3)):
        assert X.spannwahrscheinlichkeit(X.zaehle_spannende_kanten(R, C), Fraction(1, 2)) == Fraction(1, 2)
    _, us = B.laeufe_kritisch(B.KantenGitter(3, 2), 8000, 9)
    assert abs(np.mean(us <= 0.5) - 0.5) < 4 * math.sqrt(0.25 / 8000)


def test_handwerte_plan_zaehlungen_und_erwartungen():
    assert X.zaehle_spannende(3, 3, False)[3:] == [3, 22, 59, 67, 36, 9, 1]
    assert X.zaehle_spannende(3, 3, True)[3:] == [17, 67, 104, 81, 36, 9, 1]
    assert X.erwartung_k_stern(X.zaehle_spannende(3, 3, False)) == Fraction(116, 21)
    assert X.erwartung_k_stern(X.zaehle_spannende(4, 4, False)) == Fraction(78527, 8190)
    assert 84 - 17 == 67 == X.zaehle_spannende(3, 3, False)[6]  # Dualität von Hand bei k = 6: C(9,3) - M8(3)


def test_erwartung_aus_definition_gegen_summe_ueber_alle_reihenfolgen():
    """E[k*] für 2 x 2, 4er, aus allen 4! Reihenfolgen der Zellen (Definition: erste Zahl besetzter Zellen, bei der das Gitter spannt)."""
    import itertools

    summe = 0
    for reihenfolge in itertools.permutations(range(4)):
        belegt = 0
        for k, c in enumerate(reihenfolge, start=1):
            belegt |= 1 << c
            if refs.spannt_bits(belegt, 2, 2, False):
                summe += k
                break
    assert Fraction(summe, 24) == X.erwartung_k_stern(X.zaehle_spannende(2, 2, False))
