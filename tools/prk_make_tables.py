"""Erzeugt die eingefrorenen Messtabellen `data/prk_tables.json` (SplitMix64, eigene Zufalls-Seeds) und prüft sie mit `--check`.

Aufruf (im Demo-Ordner, mit dem Python des Test-venv, `OMP_NUM_THREADS=1`):
    prk_make_tables.py teil <name> [--skala 0.01]   name: rang | site8 | kanten | raster | spann | A | AB | live | snap | exakt | pruefung | alle
    prk_make_tables.py --check                      rechnet die kleinen Pruefzellen aus `pruefung` neu und vergleicht (Sekunden, kein Zeitlimit)
Mit `--skala` werden alle Laufzahlen verkleinert (Rauchtest, schreibt dann nach `data/prk_tables_klein.json`).

ENTSCHEIDUNGSKRITERIEN (vor dem ersten Lauf festgelegt, gleich dem Plan; die Zahlen des Plans sind Erwartungen, keine Vorgaben):
  K1  Rangregel/Schwellenwert „im Rauschen“ heißt: Abstand zu 0,592746 (Literatur, nur numerisch) kleiner als 2 Standardfehler. Je L einzeln beurteilen.
  K2  Die Steigung der Brandgrößen hängt von θ und L ab, wenn die Spannweite der Steigungen im Fenster 10 bis 100 über die neun freien Zellen mehr als das
      Fünffache des mittleren Fehlers beträgt. Sonst wird die Aussage gestrichen.
  K3  B gegen A (θ = 200, L = 64): B „gleicht A an“, wenn das Verhältnis der Mittel um weniger als 2 Standardfehler von 1 abweicht; sonst steht der gemessene
      Aufschlag in Prozent mit Standardfehler da.
  K4  „Selbstdual: genau die Hälfte“ gilt exakt (Aufzählung); gemessene Anteile gelten als verträglich mit 1/2, wenn sie innerhalb von 2 Standardfehlern liegen.
  Abstimm- und Messaufgaben sind getrennt: es gibt keine Abstimmung; alle Zufalls-Seeds unten sind nur für diese Messung vergeben und stehen nicht in den Tests als Presets.
Zähleinheiten: Perkolation ein Lauf (ein Zufallsgitter); Waldbrand ein Brand; Standardfehler der Mittel aus den Läufen bzw. Bränden als unabhängig (iid);
Fehler der Steigung aus zehn Blöcken der Brände. Einschwingzeit: 20 000 Ereignisse (A) bzw. 500 Brände (B) vor der Auswertung."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import prk_bond as B  # noqa: E402
import prk_brand as F  # noqa: E402
import prk_fit as T  # noqa: E402
import prk_schwelle as W  # noqa: E402

DATEI = ROOT / "data" / "prk_tables.json"
DATEI_KLEIN = ROOT / "data" / "prk_tables_klein.json"
REF4 = 0.592746  # Literatur, nur numerisch (Stufe K, QUELLEN.md §4)
REF8 = 0.407254  # Literatur, nur numerisch

# Zufalls-Seeds (je Messung ein eigener Bereich; die Läufe eines Zufalls-Seeds überlappen nicht, siehe prk_strom.lauf_strom)
SEED = {"rang": 41000, "site8": 42000, "kanten_sd": 43000, "kanten_ll": 44000, "raster": 45000, "median05": 46000, "spann": 47000, "A": 48000, "AB": 49000,
        "live": 51000, "snap": 52000, "pruefung": 53000}
LAEUFE_RANG = {16: 40000, 32: 20000, 64: 20000, 128: 3000}
LAEUFE_SITE8 = {16: 4000, 32: 4000, 64: 4000, 128: 1500}
LAEUFE_KANTEN = {16: 4000, 32: 4000, 64: 4000, 128: 800}
Q_RASTER = [0.40, 0.44, 0.46, 0.47, 0.48, 0.49, 0.50, 0.51, 0.52, 0.54, 0.56, 0.60, 0.62]
P_RASTER = [round(0.40 + 0.01 * i, 2) for i in range(36)]  # 0,40 bis 0,75
ZELLEN_A = [(L, th, False) for th in (50, 200, 1000) for L in (64, 128, 256)] + [(128, 200, True), (128, 1000, True)]
EREIGNISSE_A, EINSCHWING_A = 200000, 20000


def skaliert(n: int, skala: float, minimum: int = 20) -> int:
    return max(minimum, int(round(n * skala)))


def se(x) -> float:
    return float(np.std(np.asarray(x, dtype=float), ddof=1) / math.sqrt(len(x)))


def lade(pfad: Path) -> dict:
    return json.loads(pfad.read_text(encoding="utf-8")) if pfad.exists() else {}


def speichere(pfad: Path, schluessel: str, wert) -> None:
    daten = lade(pfad)
    daten[schluessel] = wert
    pfad.parent.mkdir(exist_ok=True)
    pfad.write_text(json.dumps(daten, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def melde(text: str) -> None:
    print(text, flush=True)


# ----------------------------------------------------------------------------------------------------------------------- Zellen
def zelle_stats(x, ref: float) -> dict:
    x = np.asarray(x, dtype=float)
    return {"laeufe": int(x.size), "mittel": float(x.mean()), "se": se(x), "sd": float(x.std(ddof=1)), "median": float(np.median(x)),
            "anteil_le_ref": float(np.mean(x <= ref)), "ref": ref}


def teil_rang(skala: float) -> dict:
    out = {}
    for L, n in LAEUFE_RANG.items():
        n = skaliert(n, skala)
        t0 = time.perf_counter()
        ks, us = W.laeufe(L, n, SEED["rang"] + L)
        N = L * L
        rr = ks / N
        d = rr - us
        sd_rang = float(rr.std(ddof=1))
        out[str(L)] = {
            "L": L, "laeufe": n, "seed": SEED["rang"] + L, "rang": zelle_stats(rr, REF4), "schwelle": zelle_stats(us, REF4),
            "diff_mittel": float(d.mean()), "diff_se": se(d), "diff_theorie": float(rr.mean() / (N + 1)),
            "sd_verhaeltnis": float(us.std(ddof=1) / sd_rang), "sd_verhaeltnis_gerechnet": float(math.sqrt(1 + REF4 * (1 - REF4) / (N * sd_rang**2))),
            "streuung_rang": sd_rang,
        }
        melde(f"rang L={L} n={n}: Rang {rr.mean():.5f} ± {se(rr):.5f}, u* {us.mean():.5f} ± {se(us):.5f} ({time.perf_counter() - t0:.0f} s)")
    # Streuungsexponent sd ~ L^-x aus aufeinanderfolgenden L (Binomialanteil nicht abgezogen)
    sds = [(L, out[str(L)]["schwelle"]["sd"]) for L in LAEUFE_RANG]
    out["exponent_sd"] = [{"von": a, "bis": b, "x": float(math.log(sa / sb) / math.log(b / a))} for (a, sa), (b, sb) in zip(sds, sds[1:])]
    return out


def teil_site8(skala: float) -> dict:
    out = {}
    for L, n in LAEUFE_SITE8.items():
        n = skaliert(n, skala)
        t0 = time.perf_counter()
        _, us = W.laeufe(L, n, SEED["site8"] + L, acht=True)
        out[str(L)] = {"L": L, "seed": SEED["site8"] + L, **zelle_stats(us, REF8)}
        melde(f"site8 L={L} n={n}: u* {us.mean():.5f} ± {se(us):.5f} ({time.perf_counter() - t0:.0f} s)")
    return out


def teil_kanten(skala: float) -> dict:
    out = {"sd": {}, "ll": {}}
    for art, spalten in (("sd", lambda L: L - 1), ("ll", lambda L: L)):
        for L, n in LAEUFE_KANTEN.items():
            n = skaliert(n, skala)
            t0 = time.perf_counter()
            g = B.KantenGitter(L, spalten(L))
            _, us = B.laeufe_kritisch(g, n, SEED["kanten_" + art] + L)
            out[art][str(L)] = {"L": L, "zeilen": L, "spalten": spalten(L), "seed": SEED["kanten_" + art] + L, **zelle_stats(us, 0.5)}
            melde(f"kanten {art} L={L} n={n}: u* {us.mean():.5f} ± {se(us):.5f}, Anteil <= 1/2 {np.mean(us <= 0.5):.3f} ({time.perf_counter() - t0:.0f} s)")
    return out


def teil_raster(skala: float) -> dict:
    n = skaliert(8000, skala)
    g = B.KantenGitter(20, 20)
    k = B.sperranteil_kurven(g, Q_RASTER, n, SEED["raster"])
    q_med = B.kreuzung(k["q"], k["median_groesste"])
    q_span = B.kreuzung(k["q"], k["spannanteil"])
    out = {"L": 20, "laeufe": n, "seed": SEED["raster"], **k, "q_median": q_med, "q_spann": q_span,
           "unterschied": None if q_med is None or q_span is None else q_span - q_med}
    melde(f"raster L=20 n={n}: q bei Median 0,5 {q_med}, q bei Spannanteil 0,5 {q_span}")
    med05 = {}
    for L in (10, 20, 30, 40):
        gl = B.KantenGitter(L, L)
        kl = B.sperranteil_kurven(gl, [0.5], skaliert(2000, skala), SEED["median05"] + L)
        med05[str(L)] = {"L": L, "laeufe": kl["laeufe"], "median": kl["median_groesste"][0], "spannanteil": kl["spannanteil"][0]}
    out["median_bei_q05"] = med05
    return out


def teil_spann(skala: float) -> dict:
    out = {}
    for art in ("zellen4", "zellen8", "kanten"):
        for L, n in ((128, 1000), (256, 500)):
            n = skaliert(n, skala, 30)
            t0 = time.perf_counter()
            seed = SEED["spann"] + L + {"zellen4": 0, "zellen8": 1000, "kanten": 2000}[art]
            if art == "kanten":
                _, us = B.laeufe_kritisch(B.KantenGitter(L, L), n, seed)
            else:
                _, us = W.laeufe(L, n, seed, acht=(art == "zellen8"))
            out[f"{art}|{L}"] = {"art": art, "L": L, "laeufe": n, "seed": seed, "p": P_RASTER, "anteil": [float(np.mean(us <= p)) for p in P_RASTER],
                                 "mittel": float(us.mean()), "median": float(np.median(us)), "se": se(us)}
            melde(f"spann {art} L={L} n={n}: Mittel u* {us.mean():.4f} ({time.perf_counter() - t0:.0f} s)")
    return out


# ----------------------------------------------------------------------------------------------------------------------- Waldbrand
def zusammenfassung(res: dict, L: int, **kopf) -> dict:
    s = res["s"]
    mittel, se_iid = T.mittel_mit_fehler(s)
    rec = {
        **kopf, "L": L, "braende": int(s.size), "mittel": mittel, "se_iid": se_iid, "median": float(np.median(s)), "maximum": int(s.max()),
        "dichte_beim_zuenden": float(np.mean(res["dichte"])), "anteil_gross": float(np.mean(s > 0.1 * L * L)),
        "gewachsen": int(res["gewachsen"]), "verbrannt": int(res["verbrannt"]),
    }
    for lo, hi in T.FENSTER:
        sl, fe = T.steigung_mit_fehler(s, lo, hi)
        rec[f"steigung_{lo}_{hi}"] = None if sl is None else round(sl, 4)
        rec[f"fehler_{lo}_{hi}"] = None if fe is None else round(fe, 4)
    mitte, dichte, zaehl = T.logbins(s, 1, 100000)
    rec["verteilung"] = {"mitte": [round(float(x), 3) for x in mitte], "dichte": [float(x) for x in dichte], "anzahl": [int(x) for x in zaehl]}
    rec["tau2_10_100"] = T.zweiter_schaetzer(s, 10, 100)
    rec["tau2_100_1000"] = T.zweiter_schaetzer(s, 100, 1000)
    return rec


def teil_A(skala: float) -> list:
    out = []
    for L, th, torus in ZELLEN_A:
        t0 = time.perf_counter()
        seed = SEED["A"] + L + th + (7 if torus else 0)
        res = F.lauf_A(L, th, skaliert(EREIGNISSE_A, skala, 2000), skaliert(EINSCHWING_A, skala, 500), seed, torus)
        out.append(zusammenfassung(res, L, theta=th, rand="Torus" if torus else "frei", ereignisse=skaliert(EREIGNISSE_A, skala, 2000), seed=seed))
        melde(f"A L={L} θ={th} {'Torus' if torus else 'frei'}: Brände {out[-1]['braende']}, Mittel {out[-1]['mittel']:.1f}, Steigung {out[-1]['steigung_10_100']} ({time.perf_counter() - t0:.0f} s)")
    return out


def theta_wirksam(L: int, theta: int) -> float:
    """θ' = ln(1 - θ/N) / ln(1 - 1/N): macht die Wachstumswahrscheinlichkeit je leerer Zelle und Ereignis gleich θ/N."""
    N = L * L
    return math.log(1 - theta / N) / math.log(1 - 1 / N)


def teil_AB(skala: float) -> dict:
    out = {}
    ev = skaliert(EREIGNISSE_A, skala, 2000)
    einsch = skaliert(EINSCHWING_A, skala, 500)

    def lauf_a(name, L, versuche, ereignisse):
        t0 = time.perf_counter()
        seed = SEED["AB"] + L + versuche
        res = F.lauf_A(L, versuche, ereignisse, einsch, seed)
        out[name] = zusammenfassung(res, L, variante="A", versuche=versuche, ereignisse=ereignisse, seed=seed)
        melde(f"{name}: Mittel {out[name]['mittel']:.1f} ± {out[name]['se_iid']:.1f} ({time.perf_counter() - t0:.0f} s)")

    def lauf_b(name, L, theta, f, braende):
        t0 = time.perf_counter()
        seed = SEED["AB"] + 1000 + L + theta + int(round(f * 1e8))
        res = F.lauf_B(L, theta, f, braende, skaliert(500, skala, 50), seed)
        N = L * L
        rec = zusammenfassung(res, L, variante="B", theta=theta, f=f, seed=seed, braende_gemessen=braende)
        rec["dauer"] = float(res["dauer"].mean())
        rec["mass"] = T.ueberlappungsmass(f, rec["dichte_beim_zuenden"] * N, rec["dauer"])
        out[name] = rec
        melde(f"{name}: Mittel {rec['mittel']:.1f} ± {rec['se_iid']:.1f}, Maß {rec['mass']:.4f} ({time.perf_counter() - t0:.0f} s)")

    lauf_a("A_200", 64, 200, ev)
    lauf_a("A_205", 64, 205, ev)
    lauf_b("B_200_2e-7", 64, 200, 2e-7, skaliert(60000, skala))
    lauf_b("B_200_2e-6", 64, 200, 2e-6, skaliert(12000, skala))
    lauf_b("B_200_2e-5", 64, 200, 2e-5, skaliert(12000, skala))
    lauf_a("A_1000", 64, 1000, ev)
    lauf_a("A_1146", 64, 1146, ev)
    lauf_b("B_1000_2e-7", 64, 1000, 2e-7, skaliert(16000, skala))
    out["theta_wirksam"] = {"64_200": theta_wirksam(64, 200), "64_1000": theta_wirksam(64, 1000), "32_200": theta_wirksam(32, 200)}
    return out


def teil_live(skala: float) -> dict:
    """Referenz für die Live-Anzeige von Experiment 5: A bei L = 32, θ = 200 und sechs Wiederholungen von B mit je 300 Bränden je f."""
    t0 = time.perf_counter()
    res = F.lauf_A(32, 200, skaliert(100000, skala, 2000), skaliert(10000, skala, 500), SEED["live"])
    a = zusammenfassung(res, 32, variante="A", versuche=200, seed=SEED["live"])
    out = {"A_32_200": a, "B": {}}
    for f in (2e-7, 2e-6, 2e-5):
        verh, mass, dauern = [], [], []
        for rep in range(6):
            r = F.lauf_B(32, 200, f, skaliert(300, skala, 50), skaliert(150, skala, 50), SEED["live"] + 100 + rep + int(round(f * 1e8)))
            verh.append(float(r["s"].mean() / a["mittel"]))
            dauern.append(float(r["dauer"].mean()))
            mass.append(T.ueberlappungsmass(f, float(np.mean(r["dichte"])) * 1024, float(r["dauer"].mean())))
        out["B"][f"{f:g}"] = {"f": f, "wiederholungen": 6, "braende": skaliert(300, skala, 50), "verhaeltnis": verh, "verhaeltnis_mittel": float(np.mean(verh)),
                              "verhaeltnis_sd": float(np.std(verh, ddof=1)), "mass": float(np.mean(mass)), "dauer": float(np.mean(dauern))}
        melde(f"live B f={f:g}: B/A {np.mean(verh):.3f} ± {np.std(verh, ddof=1):.3f} ({time.perf_counter() - t0:.0f} s)")
    return out


def teil_snap(skala: float) -> dict:
    out = {}
    for th in (50, 200, 1000):
        r = F.momentaufnahme_A(64, th, SEED["snap"] + th, skaliert(EINSCHWING_A, skala, 500), 150)
        if r is None:
            continue
        gitter, maske = r
        zeilen = ["".join("2" if maske[i, j] else str(int(gitter[i, j])) for j in range(64)) for i in range(64)]
        out[str(th)] = {"L": 64, "theta": th, "seed": SEED["snap"] + th, "zeilen": zeilen, "brandgroesse": int(maske.sum()), "baeume": int(gitter.sum())}
    return out


def teil_exakt(skala: float) -> dict:
    """Aufzählung der Kantenmengen auf 4 x 3 Knoten (17 Kanten, 131 072 Mengen); in der App eingefroren, weil sie dort mehrere Sekunden brauchen könnte."""
    import prk_exakt as X

    z = X.zaehle_spannende_kanten(4, 3)
    return {"kanten_4x3": {"zeilen": 4, "spalten": 3, "kanten": len(z) - 1, "zaehlung": z, "anzahl_spannend": int(sum(z)),
                           "anzahl_mengen": 2 ** (len(z) - 1)}}


# ----------------------------------------------------------------------------------------------------------------------- Prüfzellen
def pruefzellen() -> dict:
    """Kleine Zellen, die `--check` in Sekunden neu rechnet: exakte Ganzzahlen und Mittel (Band bei B)."""
    ks, us = W.laeufe(16, 300, SEED["pruefung"] + 16)
    ks8, us8 = W.laeufe(16, 300, SEED["pruefung"] + 17, acht=True)
    _, usk = B.laeufe_kritisch(B.KantenGitter(12, 11), 100, SEED["pruefung"] + 18)
    ra = F.lauf_A(16, 50, 4000, 500, SEED["pruefung"] + 19)
    rt = F.lauf_A(16, 50, 4000, 500, SEED["pruefung"] + 20, torus=True)
    rb = F.lauf_B(16, 20, 1e-4, 300, 50, SEED["pruefung"] + 21)
    return {
        "rang_16": {"summe_k": int(ks.sum()), "mittel_u": float(us.mean())},
        "site8_16": {"summe_k": int(ks8.sum()), "mittel_u": float(us8.mean())},
        "kanten_12x11": {"mittel_u": float(usk.mean())},
        "A_16_50": {"braende": int(ra["s"].size), "summe_s": int(ra["s"].sum()), "dT": int(ra["dT"])},
        "A_16_50_torus": {"braende": int(rt["s"].size), "summe_s": int(rt["s"].sum()), "dT": int(rt["dT"])},
        "B_16_20_1e-4": {"mittel_s": float(rb["s"].mean()), "se_s": float(rb["s"].std(ddof=1) / math.sqrt(rb["s"].size)), "braende": int(rb["s"].size)},
    }


def pruefe(vorher: dict) -> list[str]:
    """Rechnet `pruefzellen()` neu und vergleicht mit den eingefrorenen Werten; gibt die Abweichungen zurück (leer = alles gleich)."""
    jetzt = pruefzellen()
    fehler = []
    for name, soll in vorher.items():
        ist = jetzt[name]
        for k, v in soll.items():
            if name.startswith("B_"):
                if k == "mittel_s" and abs(ist[k] - v) > 6 * max(soll["se_s"], ist["se_s"]):
                    fehler.append(f"{name}.{k}: {ist[k]} gegen {v} (Band 6 Standardfehler)")
            elif isinstance(v, int):
                if ist[k] != v:
                    fehler.append(f"{name}.{k}: {ist[k]} gegen {v}")
            elif abs(ist[k] - v) > 1e-9 * max(1.0, abs(v)):
                fehler.append(f"{name}.{k}: {ist[k]} gegen {v}")
    return fehler


TEILE = {"rang": teil_rang, "site8": teil_site8, "kanten": teil_kanten, "raster": teil_raster, "spann": teil_spann, "A": teil_A, "AB": teil_AB, "live": teil_live,
         "snap": teil_snap, "exakt": teil_exakt}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="Prüfzellen neu rechnen und mit der Datei vergleichen")
    ap.add_argument("modus", nargs="?", choices=["teil"], help="teil <name>")
    ap.add_argument("name", nargs="?")
    ap.add_argument("--skala", type=float, default=1.0)
    a = ap.parse_args()
    if a.check:
        daten = lade(DATEI)
        if "pruefung" not in daten:
            print("GESAMT: 0 Prüfungen, 1 Fehler (Abschnitt `pruefung` fehlt in data/prk_tables.json)")
            return 1
        fehler = pruefe(daten["pruefung"])
        for f in fehler:
            print("ABWEICHUNG", f)
        print(f"GESAMT: {len(daten['pruefung'])} Prüfungen, {len(fehler)} Fehler")
        return 1 if fehler else 0
    if a.modus != "teil" or not a.name:
        ap.error("entweder --check oder: teil <name>")
    pfad = DATEI if a.skala == 1.0 else DATEI_KLEIN
    namen = list(TEILE) + ["pruefung"] if a.name == "alle" else [a.name]
    for n in namen:
        t0 = time.perf_counter()
        wert = pruefzellen() if n == "pruefung" else TEILE[n](a.skala)
        speichere(pfad, n, wert)
        melde(f"== {n} fertig in {time.perf_counter() - t0:.0f} s, geschrieben nach {pfad.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
