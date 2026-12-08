"""Zusammensetzung der Live-Rechnungen der App (dünn: ruft nur die Kerneinheiten der Reihe nach auf, keine eigene Regel).

Kerneinheiten: `prk_schwelle` (Zellen), `prk_bond` (Kanten), `prk_exakt` (Aufzählung), `prk_brand` (Waldbrand A und B), `prk_fit` (Anpassung),
`prk_front` (Gitterform). Zufall: SplitMix64 (`prk_strom`), jede Rechnung bekommt ihren Zufalls-Seed."""

import math
from fractions import Fraction

import numpy as np

import prk_bond as B
import prk_brand as F
import prk_cluster as K
import prk_constants as C
import prk_exakt as X
import prk_fit as T
import prk_front as P
import prk_schwelle as W

ART_SCHLUESSEL = {C.ARTEN[0]: "zellen4", C.ARTEN[1]: "zellen8", C.ARTEN[2]: "kanten"}


# ----------------------------------------------------------------------------------------------------------------------- Experiment 1
def literaturwert(art: str) -> float:
    return {"zellen4": C.P_SCHWELLE_4, "zellen8": C.P_SCHWELLE_8, "kanten": C.P_SCHWELLE_KANTEN}[ART_SCHLUESSEL[art]]


def u_stern_laeufe(art: str, L: int, anzahl: int, seed: int) -> np.ndarray:
    """u* für `anzahl` Läufe (Zufallsgitter L x L) der gewählten Art; ein Lauf liefert die ganze Folge der Gitter für alle p."""
    schluessel = ART_SCHLUESSEL[art]
    if schluessel == "kanten":
        return B.laeufe_kritisch(B.KantenGitter(L, L), anzahl, seed)[1]
    return W.laeufe(L, anzahl, seed, acht=(schluessel == "zellen8"))[1]


def spannkurve(u_stern: np.ndarray, p_werte) -> list[float]:
    """Anteil der Läufe, die bei p spannen, für jedes p."""
    return [W.spannanteil(u_stern, p) for p in p_werte]


def beispiel_lauf(art: str, L: int, p: float, seed: int) -> dict:
    """Der erste Lauf des Zufalls-Seeds bei der Wahrscheinlichkeit p: Besetzung bzw. offene Kanten, größter Cluster, spannender Cluster, Zahlen."""
    schluessel = ART_SCHLUESSEL[art]
    if schluessel == "kanten":
        g = B.KantenGitter(L, L)
        u = B.zufallskanten(seed, 0, g)
        offen = u <= p
        lab = g.komponenten(offen)
        groesse = np.bincount(lab, minlength=g.knoten)
        groesster = int(np.argmax(groesse))
        oben, unten = set(lab[: L].tolist()), set(lab[-L:].tolist())
        spann = oben & unten
        return {"art": schluessel, "L": L, "p": p, "offen": offen, "labels": lab.reshape(L, L), "groesster": groesster, "spannende": spann,
                "groesste_groesse": int(groesse.max()), "spannt": bool(spann), "anzahl_offen": int(offen.sum()), "u": u}
    acht = schluessel == "zellen8"
    u = W.zufallsgitter(seed, 0, L, L)
    occ = W.besetzt(u, p)
    lab, n = K.etiketten(occ, acht)
    groesse = np.bincount(lab.ravel(), minlength=n + 1)
    groesse[0] = 0
    groesster = int(np.argmax(groesse)) if n else 0
    oben, unten = set(lab[0].tolist()) - {0}, set(lab[-1].tolist()) - {0}
    spann = oben & unten
    return {"art": schluessel, "L": L, "p": p, "occ": occ, "labels": lab, "groesster": groesster, "spannende": spann,
            "groesste_groesse": int(groesse.max()), "spannt": bool(spann), "anzahl_besetzt": int(occ.sum()), "u": u}


# ----------------------------------------------------------------------------------------------------------------------- Experiment 2
Q_LIVE = [round(0.40 + 0.01 * i, 2) for i in range(23)]  # 0,40 bis 0,62


def definitionen_live(L: int, anzahl: int, seed: int) -> dict:
    """Vier Lesarten von „Schwelle“ auf einem Gitter der Weite L (live): Zellen 4er (Rangregel, Schwellenwert, Median) und Kanten (q bei Median der größten Komponente
    gegen q bei Spannanteil 1/2)."""
    ks, us = W.laeufe(L, anzahl, seed)
    N = L * L
    rr = ks / N
    kurve = B.sperranteil_kurven(B.KantenGitter(L, L), Q_LIVE, anzahl, seed + 1)
    q_med = B.kreuzung(kurve["q"], kurve["median_groesste"])
    q_span = B.kreuzung(kurve["q"], kurve["spannanteil"])
    return {"L": L, "laeufe": anzahl, "rang_mittel": float(rr.mean()), "rang_se": W.standardfehler(rr), "u_mittel": float(us.mean()), "u_se": W.standardfehler(us),
            "u_median": float(np.median(us)), "q_median": q_med, "q_spann": q_span,
            "unterschied": None if q_med is None or q_span is None else q_span - q_med}


# ----------------------------------------------------------------------------------------------------------------------- Experiment 3
def exakt_fall(fall: str, eingefroren: dict | None = None) -> dict:
    """Aufzählung für den gewählten Fall: Zellen (4er und 8er nebeneinander) oder Kanten; `eingefroren` liefert die Zählung für 4 x 3 Knoten."""
    if fall.startswith("Zellen"):
        R = C_ = 3 if "3 × 3" in fall else 4
        n4 = X.zaehle_spannende(R, C_, False)
        m8 = X.zaehle_spannende(R, C_, True)
        N = R * C_
        e4, e8 = X.erwartung_k_stern(n4), X.erwartung_k_stern(m8)
        dual = all(n4[k] == math.comb(N, k) - m8[N - k] for k in range(N + 1))
        return {"typ": "zellen", "R": R, "C": C_, "N": N, "n4": n4, "m8": m8, "e4": e4, "e8": e8, "dualitaet": dual}
    if "3 × 2" in fall:
        R, C_ = 3, 2
        z = X.zaehle_spannende_kanten(R, C_)
    elif "3 × 3" in fall:
        R, C_ = 3, 3
        z = X.zaehle_spannende_kanten(R, C_)
    else:
        R, C_ = 4, 3
        z = list(eingefroren["kanten_4x3"]["zaehlung"])
    M = len(z) - 1
    p_halb = Fraction(sum(z), 2**M)
    symm = all(z[k] + z[M - k] == math.comb(M, k) for k in range(M + 1))
    return {"typ": "kanten", "R": R, "C": C_, "M": M, "zaehlung": z, "p_halb": p_halb, "symmetrie": symm}


# ----------------------------------------------------------------------------------------------------------------------- Experiment 4 und 5
def zusammenfassung(res: dict, L: int, **kopf) -> dict:
    """Kennzahlen eines Waldbrand-Laufs (A oder B): Mittel mit Standardfehler, Median, Dichte beim Zünden, Steigungen in den drei Fenstern, zweiter Schätzer."""
    s = res["s"]
    rec = {**kopf, "L": L, "braende": int(s.size)}
    if s.size < 2:
        return {**rec, "mittel": None, "se_iid": None, "median": None, "dichte_beim_zuenden": None, "anteil_gross": None}
    mittel, se_iid = T.mittel_mit_fehler(s)
    rec.update({"mittel": mittel, "se_iid": se_iid, "median": float(np.median(s)), "maximum": int(s.max()), "dichte_beim_zuenden": float(np.mean(res["dichte"])),
                "anteil_gross": float(np.mean(s > 0.1 * L * L)), "gewachsen": int(res["gewachsen"]), "verbrannt": int(res["verbrannt"])})
    for lo, hi in T.FENSTER:
        sl, fe = T.steigung_mit_fehler(s, lo, hi)
        rec[f"steigung_{lo}_{hi}"] = None if sl is None else round(sl, 4)
        rec[f"fehler_{lo}_{hi}"] = None if fe is None else round(fe, 4)
    mitte, dichte, zaehl = T.logbins(s, 1, 100000)
    rec["verteilung"] = {"mitte": [round(float(x), 3) for x in mitte], "dichte": [float(x) for x in dichte], "anzahl": [int(x) for x in zaehl]}
    rec["tau2_10_100"] = T.zweiter_schaetzer(s, 10, 100)
    rec["tau2_100_1000"] = T.zweiter_schaetzer(s, 100, 1000)
    return rec


def waldbrand_live(L: int, theta: int, rand: str, seed: int) -> dict:
    """Variante A live: 40 000 Ereignisse nach 20 000 Einschwing-Ereignissen (L höchstens 64)."""
    if L > C.LIVE_A_L_MAX:
        raise ValueError(f"Live nur bis L = {C.LIVE_A_L_MAX}")
    res = F.lauf_A(L, theta, C.LIVE_A_EREIGNISSE, C.LIVE_A_EINSCHWING, seed, torus=(rand == "Torus"))
    return zusammenfassung(res, L, variante="A", theta=theta, rand=rand, ereignisse=C.LIVE_A_EREIGNISSE, seed=seed)


# ----------------------------------------------------------------------------------------------------------------------- Experiment 6
def front_live(L: int) -> dict:
    """Ankunftszeiten der Front bei 4er- und 8er-Nachbarn (ein Schritt je Zelle) und der kürzeste Weg mit Kosten 1 und √2 (Dijkstra) auf demselben L x L Gitter."""
    ank4, ank8 = P.feuerfront(L, False), P.feuerfront(L, True)
    dist = P.kuerzeste_wege_diagonal(L)
    i, j = np.indices((L, L))
    luft = np.hypot(i - L // 2, j - L // 2)
    maske = luft > 0
    return {"L": L, "ank4": ank4, "ank8": ank8, "r4": P.verhaeltnis_zeit_luftlinie(ank4), "r8": P.verhaeltnis_zeit_luftlinie(ank8),
            "dijkstra_max": float((dist[maske] / luft[maske]).max())}


def geschwindigkeit_live(f: float, wiederholungen: int, seed: int, mittel_a: float) -> dict:
    """Variante B live (L = 32, θ = 200, 800 Brände je Wiederholung) gegen das eingefrorene Mittel von A: Verhältnis je Wiederholung und Überlappungsmaß."""
    verh, masse, dauern = [], [], []
    for rep in range(wiederholungen):
        r = F.lauf_B(C.LIVE_B_L, C.LIVE_B_THETA, f, C.LIVE_B_BRAENDE, C.LIVE_B_EINSCHWING, seed + rep)
        verh.append(float(r["s"].mean() / mittel_a))
        dauern.append(float(r["dauer"].mean()))
        masse.append(T.ueberlappungsmass(f, float(np.mean(r["dichte"])) * C.LIVE_B_L**2, float(r["dauer"].mean())))
    return {"f": f, "wiederholungen": wiederholungen, "verhaeltnis": verh, "mass": float(np.mean(masse)), "dauer": float(np.mean(dauern))}
