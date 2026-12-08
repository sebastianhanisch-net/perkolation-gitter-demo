"""Anpassung im Bereich: Bins, Steigung, Fehler, zweiter Schätzer, Überlappungsmaß; Fenster ohne genug Bins geben None, nicht 0."""

import numpy as np
import pytest

import prk_fit as T
import prk_strom as S


def _pareto(n: int, tau: float, seed: int) -> np.ndarray:
    """Ganzzahlige Größen s >= 1 mit Dichte etwa s^-tau (Umkehrverfahren, abgerundet)."""
    u = S.Strom(seed).random(n)
    return np.floor((1 - u) ** (-1 / (tau - 1))).astype(int)


def test_logbins_zaehlen_alle_brände_im_fenster():
    s = np.arange(1, 1001)
    mitte, dichte, zaehl = T.logbins(s, 10, 1000)
    assert zaehl.sum() == 991  # die Größen 10 bis 1000 einschließlich
    assert np.all(np.diff(mitte) > 0)
    assert np.allclose(dichte[:-1], 1.0)  # gleich viele Brände je Größenstufe: Dichte 1 (der letzte Bin enthält zusätzlich die Größe 1000)


def test_steigung_eines_bekannten_potenzgesetzes():
    s = _pareto(300000, 2.0, 5)
    assert T.steigung(s, 10, 1000) == pytest.approx(-2.0, abs=0.1)
    assert T.zweiter_schaetzer(s, 10, 100) == pytest.approx(2.0, abs=0.1)
    steil = _pareto(300000, 3.0, 6)
    assert T.steigung(steil, 10, 100) == pytest.approx(-3.0, abs=0.15)


def test_steigung_ist_steiler_bei_steilerer_verteilung():
    assert T.steigung(_pareto(200000, 3.0, 1), 10, 100) < T.steigung(_pareto(200000, 2.0, 1), 10, 100)


def test_fenster_ohne_genug_bins_gibt_none_und_nicht_null():
    assert T.steigung(np.array([1, 2, 3, 4]), 10, 100) is None
    assert T.steigung(np.array([], dtype=int), 10, 100) is None
    assert T.steigung_mit_fehler(np.array([1, 2, 3]), 100, 1000) == (None, None)
    assert T.zweiter_schaetzer(np.array([1, 2, 3, 200]), 10, 100) is None


def test_fehler_aus_zehn_bloecken():
    s = _pareto(200000, 2.0, 7)
    sl, fe = T.steigung_mit_fehler(s, 10, 100)
    assert sl == pytest.approx(-2.0, abs=0.1) and 0 < fe < 0.1
    assert T.steigung_mit_fehler(s[:5], 10, 100)[1] is None  # zu wenig Brände für drei Blöcke


def test_mittel_mit_fehler_von_hand():
    m, se = T.mittel_mit_fehler([1, 2, 3])
    assert m == 2 and se == pytest.approx(1 / np.sqrt(3))


def test_ueberlappungsmass_ist_das_produkt():
    assert T.ueberlappungsmass(2e-6, 1500.0, 40.0) == pytest.approx(0.12)


def test_bin_regel_fuenf_je_dekade():
    mitte, _, _ = T.logbins(np.arange(1, 100000), 1, 10000)
    assert len(mitte) == 20  # fünf Bins je Dekade, vier Dekaden
    assert T.FENSTER == ((10, 100), (30, 300), (100, 1000)) and T.BINS_JE_DEKADE == 5 and T.MIN_BRAENDE_JE_BIN == 5
