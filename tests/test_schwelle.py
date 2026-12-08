"""Zellen-Perkolation: k* und u* gegen Zelle-für-Zelle-Besetzen (Union-Find), Dualität k4 + k8 = N + 1, Rangregel gegen Schwellenwert, Läufe."""

import numpy as np
import pytest

import prk_cluster as K
import prk_schwelle as W
import refs


@pytest.mark.parametrize("acht", [False, True])
def test_kritisch_gegen_zelle_fuer_zelle_mit_union_find(acht):
    rng = np.random.default_rng(7)
    for _ in range(100):
        R, C = int(rng.integers(2, 9)), int(rng.integers(2, 9))
        u = rng.random((R, C))
        k, ustern = W.kritisch(u, acht)
        k_ref, u_ref = refs.rang_zelle_fuer_zelle(u.tolist(), acht)
        assert (k, ustern) == (k_ref, u_ref)


def test_kritisch_von_hand():
    u = np.array([[0.1, 0.9, 0.9], [0.2, 0.9, 0.9], [0.3, 0.9, 0.9]])
    assert W.kritisch(u) == (3, 0.3)
    schief = np.array([[0.1, 0.9], [0.9, 0.2]])
    assert W.kritisch(schief, False) == (3, 0.9)  # 0,1 und 0,2 liegen diagonal, erst die dritte Zelle verbindet oben und unten
    assert W.kritisch(schief, True) == (2, 0.2)


def test_spannen_ist_monoton_in_k():
    rng = np.random.default_rng(8)
    for acht in (False, True):
        for _ in range(20):
            rang, _ = W.rang_gitter(rng.random((8, 8)))
            verlauf = [K.spannt_oben_unten(rang < m, acht) for m in range(65)]
            assert verlauf == sorted(verlauf)


def test_k4_plus_k8_ist_n_plus_1_auf_200_reihenfolgen():
    """Dualität auf dem Quadrat: k4(u) + k8((1 - u)^T) = N + 1 und u4*(u) + u8*((1 - u)^T) = 1, für jede Reihenfolge."""
    rng = np.random.default_rng(9)
    for _ in range(200):
        u = rng.random((8, 8))
        k4, u4 = W.kritisch(u, False)
        k8, u8 = W.kritisch((1 - u).T, True)
        assert k4 + k8 == 65
        assert abs(u4 + u8 - 1) < 1e-12


def test_vier_und_vier_ergaenzen_sich_nicht():
    """Gegenprobe: 4er mit 4er liefert nicht N + 1 (sonst wäre die Prüfung oben nichtssagend)."""
    rng = np.random.default_rng(10)
    summen = {W.kritisch(u, False)[0] + W.kritisch((1 - u).T, False)[0] for u in (rng.random((8, 8)) for _ in range(50))}
    assert summen != {65}


def test_rangregel_und_schwellenwert_auf_demselben_strom():
    """E[u*] = E[k*]/(N + 1): auf demselben Zufallsstrom liegt der Unterschied ks/(N+1) - us im Mittel bei null (innerhalb 4 Standardfehlern des Unterschieds)."""
    ks, us = W.laeufe(16, 3000, 77)
    d = ks / 257 - us
    assert abs(d.mean()) < 4 * W.standardfehler(d)


def test_zufallsgitter_wiederholbar_und_laeufe_verschieden():
    a = W.zufallsgitter(5, 0, 6, 6)
    assert np.array_equal(a, W.zufallsgitter(5, 0, 6, 6))
    assert not np.array_equal(a, W.zufallsgitter(5, 1, 6, 6))
    assert not np.array_equal(a, W.zufallsgitter(6, 0, 6, 6))
    assert a.shape == (6, 6) and a.min() >= 0 and a.max() < 1


def test_laeufe_ab_einem_lauf_gleich_dem_stueck_der_ganzen_folge():
    ks, us = W.laeufe(6, 5, 21)
    ks2, us2 = W.laeufe(6, 3, 21, erster=2)
    assert us[2:].tolist() == us2.tolist() and ks[2:].tolist() == ks2.tolist()


def test_spannanteil_randfaelle():
    us = np.array([0.4, 0.5, 0.6])
    assert W.spannanteil(us, 0.0) == 0 and W.spannanteil(us, 1.0) == 1
    assert W.spannanteil(us, 0.5) == pytest.approx(2 / 3)
    assert np.isnan(W.spannanteil(np.array([]), 0.5))


def test_standardfehler_und_besetzt():
    assert W.standardfehler([1.0, 2.0, 3.0]) == pytest.approx(1 / np.sqrt(3))
    assert np.isnan(W.standardfehler([1.0]))
    u = np.array([[0.2, 0.7]])
    assert W.besetzt(u, 0.5).tolist() == [[True, False]]
    assert W.besetzt(u, 0.7).tolist() == [[True, True]]  # u <= p


def test_ein_lauf_liefert_die_ganze_kurve():
    """Spannt bei p genau dann, wenn u* <= p: das Gitter bei p = u* spannt, bei der nächstkleineren Zahl nicht."""
    rng = np.random.default_rng(12)
    for _ in range(50):
        u = rng.random((9, 9))
        _, us = W.kritisch(u)
        assert K.spannt_oben_unten(W.besetzt(u, us))
        assert not K.spannt_oben_unten(W.besetzt(u, np.nextafter(us, 0)))
