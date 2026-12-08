"""Randfälle: kleinste Gitter, p = 0 und 1, θ = 0, leerer Wald, Torus L = 2, Fenster ohne Bins, Live-Grenzen."""

import numpy as np
import pytest

import prk_algorithm as A
import prk_bond as B
import prk_brand as F
import prk_cluster as K
import prk_constants as C
import prk_schwelle as W


def test_ein_mal_ein_gitter():
    assert W.kritisch(np.array([[0.3]])) == (1, 0.3)
    assert K.spannt_oben_unten(np.array([[True]])) and not K.spannt_oben_unten(np.array([[False]]))
    ks, us = W.laeufe(1, 20, 3)
    assert (ks == 1).all() and ((0 <= us) & (us < 1)).all()


def test_zwei_mal_zwei_gitter_alle_arten():
    ks, us = W.laeufe(2, 200, 4)
    assert set(ks.tolist()) <= {2, 3, 4}
    ks8, _ = W.laeufe(2, 200, 4, acht=True)
    assert set(ks8.tolist()) <= {2, 3}
    g = B.KantenGitter(2, 2)
    _, uk = B.laeufe_kritisch(g, 50, 4)
    assert ((0 <= uk) & (uk < 1)).all()


@pytest.mark.parametrize("art", C.ARTEN)
def test_beispiellauf_bei_p_null_und_eins(art):
    leer = A.beispiel_lauf(art, 8, 0.0, 5)
    voll = A.beispiel_lauf(art, 8, 1.0, 5)
    assert not leer["spannt"] and voll["spannt"]
    schluessel = A.ART_SCHLUESSEL[art]
    if schluessel == "kanten":
        assert leer["anzahl_offen"] == 0 and voll["anzahl_offen"] == 2 * 8 * 7
    else:
        assert leer["anzahl_besetzt"] == 0 and leer["groesste_groesse"] == 0 and voll["groesste_groesse"] == 64


@pytest.mark.parametrize("art", C.ARTEN)
def test_beispiellauf_spannt_genau_wenn_u_stern_kleiner_gleich_p(art):
    """Der Beispiellauf (Lauf 1) und die Läufe der Kurve benutzen dieselben Zufallszahlen: „spannt bei p“ gilt genau bei u* <= p."""
    u_stern = A.u_stern_laeufe(art, 8, 5, 12)
    for p in (0.3, 0.45, 0.5, 0.55, 0.6, 0.7):
        assert A.beispiel_lauf(art, 8, p, 12)["spannt"] == bool(u_stern[0] <= p), (art, p)


def test_waldbrand_theta_null_und_torus_zwei():
    r = F.lauf_A(8, 0, 500, 50, 1)
    assert r["s"].size == 0 and r["gewachsen"] == 0 and r["dT"] == 0
    t = F.lauf_A(2, 3, 600, 50, 2, torus=True)
    assert t["gewachsen"] - t["verbrannt"] == t["dT"] and t["s"].max() <= 4
    z = A.zusammenfassung(r, 8, theta=0)
    assert z["mittel"] is None and z["braende"] == 0  # keine Brände: keine Auswertung, keine Division durch null


def test_zusammenfassung_fenster_ohne_bins_gibt_none():
    res = F.lauf_A(8, 2, 3000, 100, 3)
    z = A.zusammenfassung(res, 8, theta=2)
    assert z["steigung_100_1000"] is None and z["tau2_100_1000"] is None  # L = 8: höchstens 64 Bäume


def test_live_waldbrand_nur_bis_zur_grenze():
    with pytest.raises(ValueError):
        A.waldbrand_live(C.LIVE_A_L_MAX * 2, 200, "frei", 1)


def test_live_geschwindigkeit_form_und_grenzen():
    r = A.geschwindigkeit_live(2e-5, 1, 3, 100.0)
    assert r["wiederholungen"] == 1 and len(r["verhaeltnis"]) == 1 and r["verhaeltnis"][0] > 0 and r["mass"] > 0


def test_exakt_fall_alle_fuenf_faelle():
    gefroren = {"kanten_4x3": {"zaehlung": [0] * 17 + [1]}}
    for fall in C.EXAKT_FAELLE:
        r = A.exakt_fall(fall, gefroren)
        assert r["typ"] in ("zellen", "kanten")
    assert A.exakt_fall(C.EXAKT_FAELLE[0])["dualitaet"] and A.exakt_fall(C.EXAKT_FAELLE[1])["dualitaet"]
    assert A.exakt_fall(C.EXAKT_FAELLE[2])["symmetrie"]  # 3 x 2 Knoten ist selbstdual: z(k) + z(M - k) = C(M, k)
    assert not A.exakt_fall(C.EXAKT_FAELLE[3])["symmetrie"]  # 3 x 3 Knoten nicht


def test_spannkurve_ist_monoton_und_in_null_eins():
    us = A.u_stern_laeufe(C.ARTEN[0], 8, 50, 1)
    kurve = A.spannkurve(us, [0.0, 0.3, 0.6, 0.9, 1.0])
    assert kurve == sorted(kurve) and kurve[0] == 0 and kurve[-1] == 1
