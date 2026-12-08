"""Cluster: scipy gegen Breitensuche gegen unabhängige Referenz, Torus-Umlauf, Spannprüfung."""

import numpy as np
import pytest

import prk_cluster as K
import refs


def _gleiche_zerlegung(lab_a, lab_b) -> bool:
    """Zwei Etikettierungen zerlegen die Zellen gleich, wenn die Zuordnung der Etiketten eineindeutig ist."""
    if (lab_a == 0).tolist() != (lab_b == 0).tolist():
        return False
    paare = set(zip(lab_a.ravel().tolist(), lab_b.ravel().tolist()))
    return len({a for a, _ in paare}) == len(paare) == len({b for _, b in paare})


@pytest.mark.parametrize("acht", [False, True])
def test_scipy_und_breitensuche_geben_dieselben_cluster(acht):
    rng = np.random.default_rng(3)
    for _ in range(60):
        occ = rng.random((11, 9)) < rng.choice([0.3, 0.5, 0.6])
        a, na = K.etiketten(occ, acht)
        b, nb = K.etiketten_py(occ, acht)
        assert na == nb and _gleiche_zerlegung(a, b)


@pytest.mark.parametrize("acht", [False, True])
def test_rueckfall_ohne_scipy_gibt_dasselbe(monkeypatch, acht):
    rng = np.random.default_rng(4)
    gitter = [rng.random((10, 10)) < 0.55 for _ in range(20)]
    mit = [K.etiketten(g, acht)[0] for g in gitter]
    monkeypatch.setattr(K, "_scipy_label", None)
    ohne = [K.etiketten(g, acht)[0] for g in gitter]
    assert all(_gleiche_zerlegung(a, b) for a, b in zip(mit, ohne))


def test_vier_gegen_acht_nachbarn_von_hand():
    """Zwei Zellen auf der Diagonale: bei 4er zwei Cluster, bei 8er einer."""
    occ = np.array([[1, 0], [0, 1]], dtype=bool)
    assert K.etiketten(occ, False)[1] == 2
    assert K.etiketten(occ, True)[1] == 1


@pytest.mark.parametrize("torus", [False, True])
def test_cluster_gegen_unabhaengige_breitensuche(torus):
    rng = np.random.default_rng(5)
    for _ in range(80):
        grid = rng.random((8, 7)) < rng.choice([0.4, 0.55, 0.65])
        lab, n = K.etiketten(grid, False, torus)
        for i, j in np.argwhere(grid)[:6]:
            erwartet = refs.cluster_bfs(grid.tolist(), int(i), int(j), torus)
            assert {(int(a), int(b)) for a, b in np.argwhere(lab == lab[i, j])} == erwartet
        gesehen, anzahl = set(), 0
        for i, j in np.argwhere(grid):
            if (int(i), int(j)) not in gesehen:
                gesehen |= refs.cluster_bfs(grid.tolist(), int(i), int(j), torus)
                anzahl += 1
        assert n == anzahl


def test_torus_verbindet_gegenueberliegende_raender():
    occ = np.zeros((4, 4), dtype=bool)
    occ[0, 1] = occ[3, 1] = True
    occ[1, 0] = occ[1, 3] = True
    assert K.etiketten(occ, False, False)[1] == 4
    assert K.etiketten(occ, False, True)[1] == 2


def test_torus_nur_fuer_vier_nachbarn():
    with pytest.raises(ValueError):
        K.etiketten(np.ones((3, 3), dtype=bool), True, True)


def test_spannen_von_hand():
    s = np.array([[0, 1, 0], [0, 1, 1], [0, 0, 1]], dtype=bool)
    assert K.spannt_oben_unten(s)
    schief = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=bool)
    assert not K.spannt_oben_unten(schief, False)
    assert K.spannt_oben_unten(schief, True)
    assert not K.spannt_oben_unten(np.zeros((3, 3), dtype=bool))


def test_spannen_gegen_bitmasken_referenz():
    rng = np.random.default_rng(6)
    for _ in range(300):
        R, C = int(rng.integers(1, 5)), int(rng.integers(1, 5))
        occ = rng.random((R, C)) < 0.5
        bits = sum(1 << (i * C + j) for i in range(R) for j in range(C) if occ[i, j])
        for acht in (False, True):
            assert K.spannt_oben_unten(occ, acht) == refs.spannt_bits(bits, R, C, acht)


def test_groesster_cluster_und_cluster_von():
    occ = np.array([[1, 1, 0, 1], [0, 0, 0, 1], [1, 0, 0, 1]], dtype=bool)
    assert int(K.groesster_cluster(occ).sum()) == 3
    assert K.groesster_cluster(np.zeros((2, 2), dtype=bool)).sum() == 0
    assert int(K.cluster_von(occ, 0, 0).sum()) == 2
    assert K.cluster_von(occ, 0, 2).sum() == 0  # leere Zelle
