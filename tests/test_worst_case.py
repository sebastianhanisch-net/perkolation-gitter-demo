"""Rechenbudget (prk_constants): jede Live-Rechnung am Regler-Maximum bleibt unter 10 s auf dem Messrechner. Wanduhr nur als Band: die Grenze ist drei- bis fünfmal so
groß wie die erwartete Zeit, damit parallele Last den Test nicht kippt; die Messzeiten stehen in BAU-05.md."""

import time

import pytest

import prk_algorithm as A
import prk_constants as C

GRENZE_S = 10.0


def _dauer(f) -> float:
    t0 = time.perf_counter()
    f()
    return time.perf_counter() - t0


@pytest.mark.parametrize("art", C.ARTEN)
def test_experiment_1_maximum(art):
    assert _dauer(lambda: A.u_stern_laeufe(art, C.L_LIVE_MAX, C.LAEUFE_MAX, 5)) < GRENZE_S


def test_experiment_2_maximum():
    assert _dauer(lambda: A.definitionen_live(C.L_DEFINITION[-1], C.LAEUFE_DEFINITION, 5)) < GRENZE_S


def test_experiment_3_maximum():
    assert _dauer(lambda: A.exakt_fall("Zellen 4 × 4")) < GRENZE_S
    assert _dauer(lambda: A.exakt_fall("Kanten 3 × 3 Knoten")) < GRENZE_S


@pytest.mark.parametrize("theta", C.THETA_WERTE)
def test_experiment_4_maximum(theta):
    assert _dauer(lambda: A.waldbrand_live(C.LIVE_A_L_MAX, theta, "Torus", 5)) < GRENZE_S


def test_experiment_5_maximum():
    assert _dauer(lambda: A.geschwindigkeit_live(C.F_WERTE[-1], C.LIVE_B_WIEDERHOLUNGEN, 5, 231.0)) < GRENZE_S


def test_experiment_6_maximum():
    assert _dauer(lambda: A.front_live(C.FRONT_L_MAX)) < GRENZE_S
