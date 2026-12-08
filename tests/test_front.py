"""Gitterform der Front (Handbeispiel D): Raute bei 4er, Quadrat bei 8er, Breitensuche als Orakel, Dijkstra gegen Oktagonformel."""

import math

import numpy as np
import pytest

import prk_front as P
import refs


def test_drei_mal_drei_von_hand():
    assert P.feuerfront(3, False).tolist() == [[2, 1, 2], [1, 0, 1], [2, 1, 2]]
    assert P.feuerfront(3, True).tolist() == [[1, 1, 1], [1, 0, 1], [1, 1, 1]]
    assert P.feuerfront(1, False).tolist() == [[0]]


def test_vier_nachbarn_gleich_breitensuchabstand_und_manhattan():
    L = 41
    ank = P.feuerfront(L, False)
    voll = [[1] * L for _ in range(L)]
    bfs = np.array(refs.abstand_bfs(voll, L // 2, L // 2))
    assert np.array_equal(ank, bfs)
    i, j = np.indices((L, L))
    assert np.array_equal(ank, np.abs(i - L // 2) + np.abs(j - L // 2))


def test_acht_nachbarn_sind_chebyshev():
    L = 41
    i, j = np.indices((L, L))
    assert np.array_equal(P.feuerfront(L, True), np.maximum(np.abs(i - L // 2), np.abs(j - L // 2)))


def test_verhaeltnisse_zeit_zu_luftlinie():
    lo4, hi4 = P.verhaeltnis_zeit_luftlinie(P.feuerfront(41, False))
    assert lo4 == pytest.approx(1.0) and hi4 == pytest.approx(math.sqrt(2))
    lo8, hi8 = P.verhaeltnis_zeit_luftlinie(P.feuerfront(41, True))
    assert lo8 == pytest.approx(1 / math.sqrt(2)) and hi8 == pytest.approx(1.0)


def test_dijkstra_gleich_oktagonformel_und_grenze():
    M = 61
    dist = P.kuerzeste_wege_diagonal(M)
    assert np.allclose(dist, P.oktagon_formel(M))
    i, j = np.indices((M, M))
    luft = np.hypot(i - M // 2, j - M // 2)
    r = dist[luft > 0] / luft[luft > 0]
    assert r.max() <= P.GRENZE_OKTAGON + 1e-9
    assert r.max() > 1.07  # nahe 1,0824 (Grenzwert 1/cos(pi/8) für große Gitter)
    assert P.GRENZE_OKTAGON == pytest.approx(1.0824, abs=5e-5)


def test_randfall_und_ungueltige_weite():
    with pytest.raises(ValueError):
        P.feuerfront(0, False)
    assert P.feuerfront(2, False).max() >= 1
