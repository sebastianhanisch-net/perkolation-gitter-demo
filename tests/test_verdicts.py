"""Verdikte als reine Funktionen: Handzeilen (Zahl, Vorzeichen, Richtungswörter, Grenzfälle), alle Zahlen kommen aus den Eingaben."""

from fractions import Fraction

import pytest

import prk_algorithm as A
import prk_evaluation as E


# ------------------------------------------------------------------------------------------------------------ Format
def test_zahlenformat():
    assert E.de(-0.5, 2) == "−0,50" and E.de(0.592746, 4) == "0,5927"
    assert E.de_signed(0.0, 4) == "0,0000" and E.de_signed(0.0021, 4) == "+0,0021" and E.de_signed(-0.0021, 4) == "−0,0021"
    assert E.zehnerpotenz(2e-7) == "2·10⁻⁷" and E.zehnerpotenz(2e-5) == "2·10⁻⁵" and E.zehnerpotenz(1.5e-6) == "1,5·10⁻⁶"
    assert E.tausender(200000) == "200 000" and E.tausender(7) == "7"


# ------------------------------------------------------------------------------------------------------------ Experiment 1
def test_spannen_ohne_effekt_nennt_kein_lauf_von_n():
    art, text = E.verdikt_spannen("Zellen, 4er", 64, 0.5, 0, 200)
    assert art == "info" and "spannt kein Lauf von 200" in text and "L = 64, Zellen, 4er, freier Rand" in text and "p = 0,500" in text
    assert "spannen 0 von" not in text


def test_spannen_mit_effekt_und_alle():
    art, text = E.verdikt_spannen("Kanten", 32, 0.7, 197, 200)
    assert art == "success" and "spannen 197 von 200 Läufen" in text and "Anteil 0,985" in text
    assert "spannen 200 von 200 Läufen" in E.verdikt_spannen("Kanten", 32, 0.9, 200, 200)[1]
    assert E.verdikt_spannen("Kanten", 32, 0.9, 5, 200)[0] == "info"  # unter der Hälfte: keine Erfolgsmeldung


def test_spannen_eingefroren_und_ohne_laeufe():
    assert "(eingefrorene Messung)" in E.verdikt_spannen("Zellen, 4er", 128, 0.6, 500, 1000, eingefroren=True)[1]
    assert E.verdikt_spannen("Zellen, 4er", 8, 0.5, 0, 0)[0] == "warning"


# ------------------------------------------------------------------------------------------------------------ Experiment 2
def _rang():
    def zelle(L, rm, rs, um, us, n):
        return {"L": L, "laeufe": n, "rang": {"mittel": rm, "se": rs, "ref": 0.592746}, "schwelle": {"mittel": um, "se": us, "ref": 0.592746}, "diff_mittel": rm - um}
    return {"16": zelle(16, 0.5909, 0.0003, 0.5888, 0.0003, 40000), "128": zelle(128, 0.5925, 0.0005, 0.5925, 0.0005, 3000)}


def test_schwelle_vorzeichen_und_standardfehler():
    art, text = E.verdikt_schwelle(_rang())
    assert art == "info"
    assert "L = 16: Rangregel −0,0018 (−6,2 Standardfehler), Schwellenwert −0,0039 (−13,2 Standardfehler), 40 000 Läufe" in text
    assert "L = 128: Rangregel −0,0002" in text
    assert "0,0021 bei L = 16, 0,0000 bei L = 128" in text and "unter der Rangregel" not in text  # bei L = 128 ist der Unterschied 0: kein „in beiden Fällen unter“
    positiv = _rang()
    positiv["128"]["diff_mittel"] = 0.00003
    assert "liegt in beiden Fällen unter der Rangregel k*/N (Unterschied 0,0021 bei L = 16, 0,0000 bei L = 128)" in E.verdikt_schwelle(positiv)[1]


def test_schwelle_live_unterschied_gegen_rauschen():
    live = {"L": 20, "laeufe": 300, "rang_mittel": 0.59, "rang_se": 0.004, "u_mittel": 0.584, "u_se": 0.004}
    raster = {"L": 20, "laeufe": 300, "q_median": 0.495, "q_spann": 0.503, "unterschied": 0.008}
    text = E.verdikt_schwelle_live(live, raster)[1]
    assert "der Unterschied 0,0060 ist 1,5-mal der größere Standardfehler" in text
    assert "bei q = 0,4950" in text and "Unterschied 0,0080 in q" in text
    ohne = E.verdikt_schwelle_live(live, {**raster, "unterschied": None})[1]
    assert "Kanten auf dem glatten Raster" not in ohne


# ------------------------------------------------------------------------------------------------------------ Experiment 3
def test_exakt_zellen_3x3():
    art, text = E.verdikt_exakt(A.exakt_fall("Zellen 3 × 3"), (1.0007, 0.0005))
    assert art == "success" and "116/21 + 94/21 = 10 = N + 1 = 10" in text and "512 Mengen" in text
    assert "1,0007 ± 0,0005" in text


def test_exakt_kanten_selbstdual_und_nicht():
    art, text = E.verdikt_exakt(A.exakt_fall("Kanten 3 × 2 Knoten"), None)
    assert art == "success" and "selbstdual" in text and "genau die Hälfte" in text
    art, text = E.verdikt_exakt(A.exakt_fall("Kanten 3 × 3 Knoten"), None)
    assert art == "info" and "43/64" in text and "nicht 1/2" in text and "2 752 von 4 096" in text


def test_bruch_text():
    assert E.bruch_text(Fraction(10, 1)) == "10" and E.bruch_text(Fraction(116, 21)) == "116/21"


# ------------------------------------------------------------------------------------------------------------ Experiment 4
def _zelle(L, steig, fehler=0.01, theta=200, rand="frei", s100=-2.0):
    return {"L": L, "theta": theta, "rand": rand, "ereignisse": 200000, "steigung_10_100": steig, "fehler_10_100": fehler, "steigung_30_300": steig, "fehler_30_300": fehler,
            "steigung_100_1000": s100, "fehler_100_1000": fehler}


def test_waldbrand_spannweite_in_fehlern_beide_richtungen():
    klein = [_zelle(64, -1.10), _zelle(128, -1.12), _zelle(256, -1.14)]
    art, text = E.verdikt_waldbrand(klein, 200, "10 bis 100")
    assert "zwischen −1,14 und −1,10" in text and "das 4,0-Fache des mittleren Fehlers 0,0100" in text and "nicht mehr als das Fünffache" in text
    gross = [_zelle(64, -1.00, 0.005), _zelle(128, -1.04, 0.005), _zelle(256, -1.08, 0.005)]
    text = E.verdikt_waldbrand(gross, 200, "10 bis 100")[1]
    assert "das 16,0-Fache" in text and "die Steigung hängt von θ und L ab" in text


def test_waldbrand_zu_wenige_bins_oder_zellen():
    fehlend = [_zelle(64, None), _zelle(128, -1.1)]
    assert E.verdikt_waldbrand(fehlend, 200, "10 bis 100")[0] == "warning"
    assert E.verdikt_waldbrand([], 50, "10 bis 100")[0] == "warning"
    torus = [_zelle(128, -1.1, rand="Torus"), _zelle(128, -1.2, rand="Torus")]
    assert E.verdikt_waldbrand(torus, 200, "10 bis 100")[0] == "warning"  # nur freie Zellen zählen


def test_abbruch_nur_bei_steiler_verteilung_in_allen_zellen():
    steil = [_zelle(64, -1.0, s100=-2.5), _zelle(128, -1.03, s100=-3.0)]
    text = E.abbruch_text(steil, 200)
    assert text is not None and "bricht ab etwa Größe 100 ab" in text and "zwischen −3,00 und −2,50" in text
    gemischt = [_zelle(64, -1.0, s100=-2.5), _zelle(128, -1.03, s100=-1.2)]
    assert E.abbruch_text(gemischt, 200) is None
    assert E.abbruch_text([], 200) is None


def test_steigung_text_strich_statt_null():
    assert E.steigung_text(None) == "–" and E.steigung_text(-1.1) == "−1,10"


# ------------------------------------------------------------------------------------------------------------ Experiment 5
def _ab():
    def b(mittel, mass):
        return {"mittel": mittel, "se_iid": 2.0, "mass": mass}
    return {"A_200": {"mittel": 279.0, "se_iid": 1.6}, "B_200_2e-7": b(290.0, 0.011), "B_200_2e-6": b(315.0, 0.12), "B_200_2e-5": b(750.0, 1.7)}


def test_geschwindigkeit_aufschlag_und_vielfaches():
    art, text = E.verdikt_geschwindigkeit(_ab())
    assert art == "info"
    assert "bei f = 2·10⁻⁷ (Maß 0,011) das Mittel von B liegt 3,9 % über A (290 gegen 279;" in text
    assert "bei f = 2·10⁻⁶ (Maß 0,12) das Mittel von B liegt 12,9 % über A" in text
    assert "bei f = 2·10⁻⁵ (Maß 1,70) das Mittel ist 2,7-mal so groß (750 gegen 279)" in text


def test_geschwindigkeit_darunter_wird_unter_genannt():
    ab = _ab()
    ab["B_200_2e-7"]["mittel"] = 270.0
    assert "liegt 3,2 % unter A" in E.verdikt_geschwindigkeit(ab)[1]


def test_geschwindigkeit_live_mit_und_ohne_referenz():
    live = {"f": 2e-6, "wiederholungen": 2, "verhaeltnis": [1.1, 1.2], "mass": 0.12}
    text = E.verdikt_geschwindigkeit_live(live, {"wiederholungen": 6, "verhaeltnis_mittel": 1.13, "verhaeltnis_sd": 0.03})
    assert "B/A = 1,10, 1,20" in text and "Maß 0,120" in text and "Mittel 1,13, Streuung 0,03" in text
    assert "Referenz" not in E.verdikt_geschwindigkeit_live(live, None)


# ------------------------------------------------------------------------------------------------------------ Experiment 6
def test_front_verdikt():
    art, text = E.verdikt_front((1.0, 1.4142), (0.7071, 1.0), 1.0817)
    assert art == "info" and "keine Kreisscheibe" in text and "zwischen 1,00 und 1,41" in text and "zwischen 0,71 und 1,00" in text
    assert "1,0817" in text and "Grenze 1/cos(π/8) = 1,0824" in text and "kein Zellautomat" in text


def test_front_live_zahlen_von_hand():
    fr = A.front_live(21)
    assert fr["r4"][0] == pytest.approx(1.0) and fr["r4"][1] == pytest.approx(2 ** 0.5)
    assert fr["r8"][1] == pytest.approx(1.0) and fr["dijkstra_max"] <= 1.0824 + 1e-9
