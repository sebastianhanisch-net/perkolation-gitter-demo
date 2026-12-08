"""Kanten-Perkolation: Spannen gegen Union-Find, csgraph gegen reines Python, Verlauf gegen Brute-Force, Selbstdualität in der Zufallsprobe."""

import numpy as np
import pytest

import prk_bond as B
import refs


def _spannt_ref(g: B.KantenGitter, offen) -> bool:
    uf = refs.UF(g.knoten)
    for e in np.flatnonzero(offen):
        uf.union(int(g.eu[e]), int(g.ev[e]))
    return any(uf.find(a) == uf.find(g.knoten - g.C + b) for a in range(g.C) for b in range(g.C))


def test_kantenzahl_und_reihenfolge():
    g = B.KantenGitter(3, 4)
    assert g.M == 3 * 3 + 2 * 4 and g.knoten == 12
    assert g.eu[: 9].tolist()[:3] == [0, 1, 2] and g.ev[:3].tolist() == [1, 2, 3]  # erst waagerecht
    assert g.eu[9:12].tolist() == [0, 1, 2] and g.ev[9:12].tolist() == [4, 5, 6]  # dann senkrecht


@pytest.mark.parametrize("R,C", [(2, 2), (4, 3), (5, 5)])
def test_spannt_gegen_union_find(R, C):
    g = B.KantenGitter(R, C)
    rng = np.random.default_rng(R * 10 + C)
    for _ in range(150):
        offen = rng.random(g.M) < rng.choice([0.3, 0.5, 0.7])
        if R > 1:
            assert g.spannt(offen) == _spannt_ref(g, offen)


def test_komponenten_scipy_gegen_reines_python():
    g = B.KantenGitter(6, 5)
    rng = np.random.default_rng(3)
    for _ in range(40):
        offen = rng.random(g.M) < 0.45
        a = g.komponenten(offen)
        b = B.komponenten_py(g.knoten, g.eu[offen], g.ev[offen])
        paare = set(zip(a.tolist(), b.tolist()))
        assert len({x for x, _ in paare}) == len(paare) == len({y for _, y in paare})


def test_rueckfall_ohne_scipy(monkeypatch):
    g = B.KantenGitter(5, 5)
    rng = np.random.default_rng(4)
    offen = rng.random(g.M) < 0.5
    mit = g.spannt(offen), g.groesster_anteil(offen)
    monkeypatch.setattr(B, "connected_components", None)
    assert (g.spannt(offen), g.groesster_anteil(offen)) == mit


def test_kritisch_gegen_brute_force():
    g = B.KantenGitter(4, 3)
    rng = np.random.default_rng(5)
    for _ in range(60):
        u = rng.random(g.M)
        reihenfolge = np.argsort(u, kind="stable")
        k_ref = next(m for m in range(g.M + 1) if _spannt_ref(g, np.isin(np.arange(g.M), reihenfolge[:m])))
        k, ustern = g.kritisch(u)
        assert k == k_ref and ustern == u[reihenfolge[k - 1]]


def test_verlauf_absteigend_gegen_brute_force():
    g = B.KantenGitter(3, 3)
    rng = np.random.default_rng(6)
    for _ in range(25):
        u = rng.random(g.M)
        groesste, m_spann = g.verlauf_absteigend(u)
        reihenfolge = np.argsort(-u, kind="stable")
        for m in range(g.M + 1):
            offen = np.isin(np.arange(g.M), reihenfolge[:m])
            assert groesste[m] == np.bincount(g.komponenten(offen)).max(), m
        assert m_spann == next(m for m in range(g.M + 1) if _spannt_ref(g, np.isin(np.arange(g.M), reihenfolge[:m])))


def test_selbstduales_gitter_haelfte_spannt_in_der_zufallsprobe():
    """R x (R - 1) Knoten: u* <= 1/2 in genau der Hälfte der Läufe (Binomial, 4 Standardfehler); R x R: nicht gleich (viele Läufe)."""
    g = B.KantenGitter(5, 4)
    _, us = B.laeufe_kritisch(g, 2500, 9)
    anteil = np.mean(us <= 0.5)
    assert abs(anteil - 0.5) < 4 * np.sqrt(0.25 / 2500)


def test_eine_zeile_spannt_immer_und_k_ist_null():
    g = B.KantenGitter(1, 4)
    assert g.spannt(np.zeros(g.M, dtype=bool))
    assert g.kritisch(np.random.default_rng(1).random(g.M)) == (0, 0.0)


def test_ungueltiges_gitter():
    with pytest.raises(ValueError):
        B.KantenGitter(0, 3)


def test_sperranteil_kurven_endpunkte():
    g = B.KantenGitter(4, 4)
    k = B.sperranteil_kurven(g, [0.0, 1.0], 30, 5)
    assert k["spannanteil"] == [1.0, 0.0]
    assert k["median_groesste"] == [1.0, 1 / 16]


def test_kreuzung():
    assert B.kreuzung([0, 1, 2], [0.0, 0.4, 0.8], 0.5) == pytest.approx(1.25)
    assert B.kreuzung([0, 1], [0.1, 0.2], 0.5) is None
    assert B.kreuzung([0, 1], [0.5, 0.9], 0.5) == 0


def test_groesster_anteil_von_hand():
    g = B.KantenGitter(2, 2)  # Kanten: (0,1), (2,3), (0,2), (1,3)
    assert g.groesster_anteil(np.array([True, False, False, False])) == 0.5
    assert g.groesster_anteil(np.array([True, True, True, True])) == 1.0
    assert g.groesster_anteil(np.zeros(4, dtype=bool)) == 0.25
