"""Claims-Tests: jede Zahl der README und der Presets wird aus den eingefrorenen Tabellen (data/prk_tables.json) bzw. live neu gerechnet.

Die Zeichenketten in `zeilen()` werden aus den Tabellen mit denselben Formatfunktionen wie in der App gebildet und müssen WÖRTLICH in der README stehen
(`test_readme_enthaelt_jede_zahl`). Die eingefrorenen Tabellen selbst prüft `tools/prk_make_tables.py --check` (kleine Zellen werden neu gerechnet)
und `test_tabellen_pruefzellen_stimmen`; die Preset-Fälle rechnet `test_preset_verdikte` live mit dem Zufalls-Seed des Presets neu."""

import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import prk_algorithm as A
import prk_constants as C
import prk_evaluation as E

WURZEL = Path(__file__).resolve().parent.parent
README = (WURZEL / "README.md").read_text(encoding="utf-8")
REF4, REF8 = C.P_SCHWELLE_4, C.P_SCHWELLE_8


def zeilen(T: dict) -> dict:
    """Schlüssel -> Zeichenkette, die so in der README steht."""
    z = {}
    for k in ("16", "32", "64", "128"):
        r = T["rang"][k]
        a, b = r["rang"], r["schwelle"]
        z[f"rang_{k}"] = (f"L = {k}: Rangregel {E.de(a['mittel'], 4)} ± {E.de(a['se'], 4)} ({E.de_signed((a['mittel'] - REF4) / a['se'], 1)} Standardfehler), "
                          f"Schwellenwert {E.de(b['mittel'], 4)} ± {E.de(b['se'], 4)} ({E.de_signed((b['mittel'] - REF4) / b['se'], 1)} Standardfehler), {E.tausender(r['laeufe'])} Läufe")
        z[f"diff_{k}"] = f"L = {k}: Rangregel minus Schwellenwert {E.de(r['diff_mittel'], 5)} ± {E.de(r['diff_se'], 5)} (Rechnung {E.de(r['diff_theorie'], 5)})"
        s8 = T["site8"][k]
        z[f"site8_{k}"] = f"L = {k}: {E.de(s8['mittel'], 4)} ± {E.de(s8['se'], 4)} ({E.de_signed((s8['mittel'] - REF8) / s8['se'], 1)} Standardfehler, {E.tausender(s8['laeufe'])} Läufe)"
        sd, ll = T["kanten"]["sd"][k], T["kanten"]["ll"][k]
        z[f"kanten_{k}"] = (f"L = {k}: {E.de(sd['anteil_le_ref'], 3)} bei {k} × {int(k) - 1} Knoten, {E.de(ll['anteil_le_ref'], 3)} bei {k} × {k} Knoten "
                            f"({E.tausender(sd['laeufe'])} Läufe je Gitter)")
    s4, s8 = T["spann"]["zellen4|128"], T["spann"]["zellen8|128"]
    summe, se = s4["mittel"] + s8["mittel"], math.hypot(s4["se"], s8["se"])
    z["summe_128"] = f"{E.de(summe, 4)} ± {E.de(se, 4)} ({E.de(abs(summe - 1) / se, 1)} Standardfehler von 1)"
    r = T["raster"]
    z["raster"] = f"q = {E.de(r['q_median'], 4)} gegen q = {E.de(r['q_spann'], 4)}, Unterschied {E.de(r['unterschied'], 4)}"
    for name in ("Zellen 3 × 3", "Zellen 4 × 4"):
        f = A.exakt_fall(name)
        z[f"exakt_{name}"] = f"{name}: E[k*₄] = {E.bruch_text(f['e4'])}, E[k*₈] = {E.bruch_text(f['e8'])}, Summe {E.bruch_text(f['e4'] + f['e8'])}"
    for name in ("Kanten 3 × 2 Knoten", "Kanten 3 × 3 Knoten"):
        f = A.exakt_fall(name)
        z[f"exakt_{name}"] = f"{name}: {E.bruch_text(f['p_halb'])} der {E.tausender(2 ** f['M'])} Kantenmengen"
    f43 = A.exakt_fall("Kanten 4 × 3 Knoten (eingefroren)", T["exakt"])
    z["exakt_4x3"] = f"Kanten 4 × 3 Knoten: {E.bruch_text(f43['p_halb'])} der {E.tausender(2 ** f43['M'])} Kantenmengen"
    frei = [a for a in T["A"] if a["rand"] == "frei"]
    sl = [a["steigung_10_100"] for a in frei]
    mf = sum(a["fehler_10_100"] for a in frei) / len(frei)
    z["spannweite"] = f"zwischen {E.de(min(sl), 2)} und {E.de(max(sl), 2)}, Spannweite {E.de(max(sl) - min(sl), 3)}, das {E.de((max(sl) - min(sl)) / mf, 1)}-Fache des mittleren Fehlers {E.de(mf, 4)}"
    d = [a["dichte_beim_zuenden"] for a in T["A"]]
    z["dichte"] = f"{E.de(min(d), 2)} bis {E.de(max(d), 2)}"
    for L in (64, 128, 256):
        a = next(x for x in frei if x["theta"] == 50 and x["L"] == L)
        z[f"theta50_{L}"] = f"L = {L}: {E.de(a['steigung_10_100'], 2)} im Fenster 10 bis 100, {E.de(a['steigung_100_1000'], 2)} im Fenster 100 bis 1000"
    fr, to = (next(x for x in T["A"] if x["theta"] == 200 and x["L"] == 128 and x["rand"] == r_) for r_ in ("frei", "Torus"))
    z["torus"] = (f"Baumdichte beim Zünden {E.de(fr['dichte_beim_zuenden'], 3)} (frei) gegen {E.de(to['dichte_beim_zuenden'], 3)} (Torus), "
                  f"mittlere Brandgröße {E.de(fr['mittel'], 1)} gegen {E.de(to['mittel'], 1)}")
    ab = T["AB"]
    a200 = ab["A_200"]
    for f in C.F_WERTE:
        b = ab[f"B_200_{f:g}".replace("e-0", "e-")]
        r_, zs = E.prozent_ueber(b, a200)
        if b["mittel"] >= 2 * a200["mittel"]:
            z[f"ab_{f:g}"] = f"f = {E.zehnerpotenz(f)}: Maß {E.de(b['mass'], 3 if b['mass'] < 0.1 else 2)}, Mittel {E.de(b['mittel'] / a200['mittel'], 1)}-mal so groß ({E.de(b['mittel'], 0)} gegen {E.de(a200['mittel'], 0)})"
        else:
            z[f"ab_{f:g}"] = f"f = {E.zehnerpotenz(f)}: Maß {E.de(b['mass'], 3 if b['mass'] < 0.1 else 2)}, Mittel {E.de(r_ * 100, 1)} % über A ({E.de(zs, 1)} Standardfehler)"
    a205, b7 = ab["A_205"], ab["B_200_2e-7"]
    r_, zs = E.prozent_ueber(b7, a205)
    z["a205"] = f"A mit θ' = {E.de(T['AB']['theta_wirksam']['64_200'], 1)}: Mittel {E.de(a205['mittel'], 1)}; B bei f = 2·10⁻⁷ liegt dann {E.de(r_ * 100, 1)} % darüber ({E.de(zs, 1)} Standardfehler)"
    a1000, b1000 = ab["A_1000"], ab["B_1000_2e-7"]
    r_, zs = E.prozent_ueber(b1000, a1000)
    z["ab_1000"] = f"θ = 1000: Maß {E.de(b1000['mass'], 3)}, Mittel {E.de(r_ * 100, 1)} % über A"
    for key, b in T["live"]["B"].items():
        z[f"live_{key}"] = f"f = {E.zehnerpotenz(b['f'])}: B/A = {E.de(b['verhaeltnis_mittel'], 2)} ± {E.de(b['verhaeltnis_sd'], 2)}"
    fr41 = A.front_live(41)
    z["front_41"] = (f"4er {E.de(fr41['r4'][0], 2)} bis {E.de(fr41['r4'][1], 2)}, 8er {E.de(fr41['r8'][0], 2)} bis {E.de(fr41['r8'][1], 2)}, "
                     f"Dijkstra höchstens {E.de(fr41['dijkstra_max'], 4)}")
    return z


def test_readme_enthaelt_jede_zahl(tabellen):
    fehlend = {k: v for k, v in zeilen(tabellen).items() if v not in README}
    assert not fehlend, "\n".join(f"{k}: {v}" for k, v in fehlend.items())


def test_tabellen_pruefzellen_stimmen():
    """`tools/prk_make_tables.py --check` rechnet die kleinen Prüfzellen neu (Ganzzahlen exakt, B als Band) und meldet 0 Fehler."""
    res = subprocess.run([sys.executable, "-X", "utf8", "-B", str(WURZEL / "tools" / "prk_make_tables.py"), "--check"], capture_output=True, text=True, encoding="utf-8",
                         stdin=subprocess.DEVNULL, timeout=300, cwd=WURZEL)
    assert res.returncode == 0 and "0 Fehler" in res.stdout, res.stdout + res.stderr


# ------------------------------------------------------------------------------------------------------------ Aussagen aus Plan und README
def test_unter_der_schwelle_bei_kleinem_gitter(tabellen):
    """Rangregel und Schwellenwert liegen bei L = 16 und 32 unter der Literaturschwelle (mehr als 2 Standardfehler). Bei L = 64 und 128 sagt die eigene Stichprobe nichts
    über „darunter“ oder „darüber“: eine größere Stichprobe der Prüfung (L = 64, 80 000 Läufe) liegt bei −3,9 und −5,0 Standardfehlern. Geprüft wird dort nur, dass die
    Abstände in der Tabelle endlich und höchstens 3 Standardfehler groß sind (Grenze der eigenen Stichprobe, kein Beleg für die Lage der Schwelle)."""
    for k, unter in (("16", True), ("32", True), ("64", None), ("128", None)):
        r = tabellen["rang"][k]
        for regel in ("rang", "schwelle"):
            abstand = (r[regel]["mittel"] - REF4) / r[regel]["se"]
            if unter is None:
                assert math.isfinite(abstand) and abs(abstand) < 3, (k, regel, abstand)
            else:
                assert abstand < -2, (k, regel, abstand)


def test_schwellenwert_unter_rangregel_und_formel(tabellen):
    for k, r in tabellen["rang"].items():
        if not k.isdigit():
            continue
        assert r["diff_mittel"] > 0
        assert abs(r["diff_mittel"] - r["diff_theorie"]) < 4 * r["diff_se"] + 1e-4  # E[k*]/(N (N + 1)) gegen gemessen
    assert [x["x"] for x in tabellen["rang"]["exponent_sd"]] == pytest.approx([0.72, 0.72, 0.75], abs=0.01)


def test_summe_4er_8er_ist_eins_im_rahmen_des_fehlers(tabellen):
    s4, s8 = tabellen["spann"]["zellen4|128"], tabellen["spann"]["zellen8|128"]
    assert abs(s4["mittel"] + s8["mittel"] - 1) < 2 * math.hypot(s4["se"], s8["se"])


def test_selbstduale_kanten_im_rahmen_von_zwei_fehlern(tabellen):
    """K4: gemessene Anteile u* <= 1/2 sind auf R x (R - 1) Knoten mit 1/2 verträglich (2 Standardfehler der Binomialverteilung)."""
    for k, z in tabellen["kanten"]["sd"].items():
        assert abs(z["anteil_le_ref"] - 0.5) < 2 * math.sqrt(0.25 / z["laeufe"]), k


def test_waldbrand_k2_steigung_haengt_von_theta_und_l_ab(tabellen):
    """K2: Spannweite der Steigungen im Fenster 10 bis 100 über die neun freien Zellen mehr als das Fünffache des mittleren Fehlers."""
    frei = [a for a in tabellen["A"] if a["rand"] == "frei"]
    assert len(frei) == 9
    sl = [a["steigung_10_100"] for a in frei]
    assert max(sl) - min(sl) > 5 * (sum(a["fehler_10_100"] for a in frei) / 9)


def test_waldbrand_theta50_bricht_ab(tabellen):
    for a in tabellen["A"]:
        if a["theta"] == 50:
            assert a["steigung_100_1000"] < -1.5 and a["steigung_10_100"] > -1.2


def test_waldbrand_bilanz_in_den_tabellen(tabellen):
    """Wachstum minus Verbrennung ist die Änderung der Baumzahl: in den Tabellen bleibt sie klein gegen das Wachstum (Einschwingzeit 20 000 Ereignisse)."""
    for a in tabellen["A"]:
        assert abs(a["gewachsen"] - a["verbrannt"]) < 0.01 * a["gewachsen"], a["L"]


def test_k3_b_gegen_a(tabellen):
    ab = tabellen["AB"]
    r7, z7 = E.prozent_ueber(ab["B_200_2e-7"], ab["A_200"])
    r6, z6 = E.prozent_ueber(ab["B_200_2e-6"], ab["A_200"])
    r5, _ = E.prozent_ueber(ab["B_200_2e-5"], ab["A_200"])
    assert 0 < r7 < 0.10 and z7 > 2 and 0.10 < r6 < 0.25 and r5 > 1.25  # Band aus dem Plan (4): < 0,10 bei Maß <= 0,03; > 1,25 bei Maß >= 0,3
    assert ab["B_200_2e-7"]["mass"] <= 0.03 and ab["B_200_2e-5"]["mass"] >= 0.3
    r1000, _ = E.prozent_ueber(ab["B_1000_2e-7"], ab["A_1000"])
    assert r1000 < 0.10 and ab["B_1000_2e-7"]["mass"] <= 0.03


def test_wachstum_mit_zuruecklegen_erklaert_einen_teil_des_aufschlags(tabellen):
    """A mit der wirksamen Versuchszahl θ' (gleiche Wachstumswahrscheinlichkeit je leerer Zelle wie B) liegt über A mit θ: der Aufschlag von B schrumpft."""
    ab = tabellen["AB"]
    assert ab["A_205"]["mittel"] > ab["A_200"]["mittel"]
    assert ab["theta_wirksam"]["64_200"] == pytest.approx(math.log(1 - 200 / 4096) / math.log(1 - 1 / 4096))
    assert round(ab["theta_wirksam"]["64_200"]) == 205 and round(ab["theta_wirksam"]["64_1000"]) == 1146
    r_alt, _ = E.prozent_ueber(ab["B_200_2e-7"], ab["A_200"])
    r_neu, z_neu = E.prozent_ueber(ab["B_200_2e-7"], ab["A_205"])
    assert r_neu < r_alt and abs(z_neu) < 2.5


def test_live_referenz_streuung(tabellen):
    b = tabellen["live"]["B"]
    assert b["2e-07"]["verhaeltnis_mittel"] < 1.10 and b["2e-06"]["verhaeltnis_mittel"] < 1.15 and b["2e-05"]["verhaeltnis_mittel"] > 1.25
    assert max(x["verhaeltnis_sd"] for x in b.values()) < 0.06


def test_schnappschuesse_sind_vollstaendige_cluster(tabellen):
    for th, s in tabellen["snap"].items():
        zeilen_ = np.array([[int(c) for c in z] for z in s["zeilen"]])
        assert int((zeilen_ == 2).sum()) == s["brandgroesse"]
        assert int(((zeilen_ == 1) | (zeilen_ == 2)).sum()) == s["baeume"]


# ------------------------------------------------------------------------------------------------------------ Preset-Verdikte live
@pytest.mark.parametrize("name,k_erwartet", [
    ("Standardfall (Voreinstellung)", 126), ("Unter der Schwelle (p = 0,50)", 0), ("Nahe der Schwelle (p = 0,59)", 92), ("Über der Schwelle (p = 0,70)", 200),
    ("8er-Nachbarn (p = 0,45)", 187), ("Kanten statt Zellen (p = 0,50)", 109),
])
def test_preset_verdikte(name, k_erwartet):
    """Die Zahl der spannenden Läufe je Preset (Zufalls-Seed des Presets, 200 Läufe), wie in README und App; das Verdikt nennt sie."""
    p = C.PRESETS[name]
    u = A.u_stern_laeufe(p["art"], p["l"], p["n"], p["seed"])
    k = int((u <= p["p"]).sum())
    assert k == k_erwartet
    art_kurz = {"zellen4": "Zellen, 4er", "zellen8": "Zellen, 8er", "kanten": "Kanten"}[A.ART_SCHLUESSEL[p["art"]]]
    text = E.verdikt_spannen(art_kurz, p["l"], p["p"], k, p["n"])[1]
    assert (f"spannt kein Lauf von {p['n']}" in text) if k == 0 else (f"spannen {k} von {p['n']} Läufen" in text)


def test_preset_hilfetexte_stimmen_mit_den_messungen(tabellen):
    h = C.PRESET_HELP
    assert "0,5927" in h["Nahe der Schwelle (p = 0,59)"] and f"{REF4:.4f}".replace(".", ",") == "0,5927"
    assert abs(tabellen["spann"]["zellen8|256"]["mittel"] - 0.41) < 0.01 and "0,41" in h["8er-Nachbarn (p = 0,45)"]
    ab = tabellen["AB"]
    assert ab["B_200_2e-5"]["mittel"] > 2 * ab["A_200"]["mittel"] and "doppelt" in h["Endliche Brandgeschwindigkeit (f = 2·10⁻⁵)"]
    kl = [a for a in tabellen["A"] if a["theta"] == 50]
    assert all(a["steigung_100_1000"] < -1.5 for a in kl) and "bricht" in h["Waldbrand θ = 50"]
    assert "32 × 32" in h["Kanten statt Zellen (p = 0,50)"] and 0.45 < tabellen["kanten"]["ll"]["32"]["anteil_le_ref"] < 0.55 + 0.05


def test_readme_testzahl_stimmt_mit_der_suite():
    m = re.search(r"\*\*(\d+) Tests\*\*", README)
    assert m, "README nennt die Zahl der Tests nicht im Format „**N Tests**“"
    res = subprocess.run([sys.executable, "-X", "utf8", "-B", "-m", "pytest", "tests", "--collect-only", "-q", "-p", "no:cacheprovider"], capture_output=True, text=True,
                         encoding="utf-8", stdin=subprocess.DEVNULL, timeout=300, cwd=WURZEL)
    n = re.search(r"(\d+) tests? collected", res.stdout)
    assert n and int(n.group(1)) == int(m.group(1)), (res.stdout[-300:], m.group(1))


def test_konstanten_der_readme(tabellen):
    """Laufzahlen und Größen, die die README im Fließtext nennt, stehen so in den Tabellen bzw. Konstanten."""
    assert tabellen["raster"]["L"] == 20 and tabellen["raster"]["laeufe"] == 8000
    assert {a["ereignisse"] for a in tabellen["A"]} == {200000} and C.EINSCHWING_EINGEFROREN == 20000
    assert tabellen["live"]["B"]["2e-07"]["braende"] == C.LIVE_B_BRAENDE == 300 and tabellen["live"]["B"]["2e-07"]["wiederholungen"] == 6
    assert C.LIVE_A_EREIGNISSE == 15000 and C.LIVE_B_L == 32 and C.LIVE_B_WIEDERHOLUNGEN == 2
    assert {(a["L"], a["theta"]) for a in tabellen["A"] if a["rand"] == "frei"} == {(L, t) for L in (64, 128, 256) for t in (50, 200, 1000)}
    assert {(a["L"], a["theta"]) for a in tabellen["A"] if a["rand"] == "Torus"} == {(128, 200), (128, 1000)}
    assert {tabellen["AB"][k]["L"] for k in ("A_200", "B_200_2e-7", "B_200_2e-6", "B_200_2e-5")} == {64}
    assert len(tabellen["exakt"]["kanten_4x3"]["zaehlung"]) - 1 == 17


def test_verdikte_der_app_nennen_dieselben_zahlen_wie_die_readme(tabellen):
    """Die Verdikt-Sätze der App (aus denselben Tabellen) enthalten die Zahlen der README-Zeilen: gleiche Rundung, gleiche Richtung."""
    z = zeilen(tabellen)
    text = E.verdikt_geschwindigkeit(tabellen["AB"])[1]
    for f in C.F_WERTE:
        zeile = z[f"ab_{f:g}"]
        for teil in re.findall(r"\d+,\d+ % über A|\d+,\d+-mal so groß", zeile):
            assert teil in text, (zeile, text)
    assert "17,5-Fache" in E.verdikt_waldbrand(tabellen["A"], 200, "10 bis 100")[1] and "17,5-Fache" in z["spannweite"]
    assert E.verdikt_exakt(A.exakt_fall("Zellen 4 × 4"), None)[1].startswith("E[k*₄] + E[k*₈] = 78527/8190 + 60703/8190 = 17 = N + 1 = 17")
    assert E.de(tabellen["rang"]["16"]["rang"]["mittel"] - REF4, 4) in E.verdikt_schwelle(tabellen["rang"])[1]
