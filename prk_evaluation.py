"""Verdikte und Kennzahlen als reine Funktionen: `verdikt_*(…) -> (Art, Text)`; die App ruft `getattr(st, Art)(Text)`.

Jede Zahl im Text kommt aus den übergebenen Zeilen (gerechnet oder eingefroren), keine steht fest im Code. Zahlen im deutschen Format (Komma, echtes Minus)."""

import math
from fractions import Fraction

import prk_constants as C

FENSTER_SCHLUESSEL = {"10 bis 100": (10, 100), "30 bis 300": (30, 300), "100 bis 1000": (100, 1000)}


def de(x: float, stellen: int = 2) -> str:
    """Zahl mit Dezimalkomma und echtem Minuszeichen."""
    return f"{x:.{stellen}f}".replace(".", ",").replace("-", "−")


def de_signed(x: float, stellen: int = 4) -> str:
    return ("+" if x > 0 else "") + de(x, stellen) if x != 0 else de(0.0, stellen)


def tausender(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def zehnerpotenz(f: float) -> str:
    """2e-07 -> „2·10⁻⁷“."""
    mantisse, exponent = f"{f:e}".split("e")
    m = mantisse.rstrip("0").rstrip(".").replace(".", ",")
    e = int(exponent)
    hoch = str(abs(e)).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{m}·10{'⁻' if e < 0 else ''}{hoch}"


def art_text(art: str) -> str:
    return art


# ----------------------------------------------------------------------------------------------------------------------- Experiment 1
def verdikt_spannen(art: str, L: int, p: float, k: int, n: int, eingefroren: bool = False) -> tuple[str, str]:
    """Wie viele der n Läufe spannen bei der Wahrscheinlichkeit p? Der Satz nennt Art, L und Rand; bei k = 0 steht ausdrücklich, dass kein Lauf spannt."""
    herkunft = " (eingefrorene Messung)" if eingefroren else ""
    ort = f"L = {L}, {art_text(art)}, freier Rand"
    if n <= 0:
        return "warning", "Ohne Läufe gibt es nichts zu zählen."
    anteil = k / n
    se = math.sqrt(anteil * (1 - anteil) / n)
    zahl = f"spannen {k} von {n} Läufen" if k else f"spannt kein Lauf von {n}"
    text = (f"Bei p = {de(p, 3)} {zahl} ({ort}){herkunft}. Anteil {de(anteil, 3)} ± {de(se, 3)} (Standardfehler aus {n} Läufen; die Läufe zählen als unabhängig)."
            f" Gerechnet wird mit der Regel „spannt bei p genau dann, wenn u* ≤ p“.")
    return ("success" if anteil >= 0.5 else "info"), text


# ----------------------------------------------------------------------------------------------------------------------- Experiment 2
def abstand_zeile(zelle_rang: dict, zelle_schwelle: dict, L: int, n: int) -> str:
    ref = zelle_rang["ref"]
    d_r = zelle_rang["mittel"] - ref
    d_u = zelle_schwelle["mittel"] - ref
    return (f"L = {L}: Rangregel {de_signed(d_r)} ({de_signed(d_r / zelle_rang['se'], 1)} Standardfehler), Schwellenwert {de_signed(d_u)} "
            f"({de_signed(d_u / zelle_schwelle['se'], 1)} Standardfehler), {tausender(n)} Läufe")


def verdikt_schwelle(rang: dict, kleinste: str = "16", groesste: str = "128") -> tuple[str, str]:
    """Rangregel und Schwellenwert gegen die Literaturschwelle 0,5927 (Zellen, 4er, freier Rand) bei kleinem und großem L; Abstände mit Vorzeichen in Einheiten
    und in Standardfehlern, damit der Satz für jede Messung stimmt (negativ = darunter)."""
    a, b = rang[kleinste], rang[groesste]
    unterschiede = f"{de(a['diff_mittel'], 4)} bei L = {a['L']}, {de(b['diff_mittel'], 4)} bei L = {b['L']}"
    if a["diff_mittel"] > 0 and b["diff_mittel"] > 0:
        satz = f"Der Schwellenwert u* liegt in beiden Fällen unter der Rangregel k*/N (Unterschied {unterschiede})."
    else:
        satz = f"Unterschied Rangregel minus Schwellenwert: {unterschiede}."
    text = (f"Mittel gegen die Literaturschwelle {de(C.P_SCHWELLE_4, 4)} (Zellen, 4er, freier Rand; Abstand = Mittel − Literaturwert): "
            f"{abstand_zeile(a['rang'], a['schwelle'], a['L'], a['laeufe'])}; {abstand_zeile(b['rang'], b['schwelle'], b['L'], b['laeufe'])}. {satz}")
    return "info", text


def verdikt_raster(raster: dict) -> tuple[str, str]:
    """Kanten auf dem glatten Raster (eingefroren): zwei Lesarten von „Schwelle“ liegen bei q = 0,5 nicht zusammen."""
    med05 = raster["median_bei_q05"]
    teile = ", ".join(f"L = {med05[k]['L']}: {de(med05[k]['median'], 3)}" for k in sorted(med05, key=int))
    return "info", (f"Kanten auf {raster['L']} × {raster['L']} Knoten ({tausender(raster['laeufe'])} Läufe, eingefroren): der Median der größten Komponente erreicht den Anteil 0,5 "
                    f"bei q = {de(raster['q_median'], 4)}, der Spannanteil erreicht 1/2 bei q = {de(raster['q_spann'], 4)}; Unterschied {de(raster['unterschied'], 4)} in q "
                    f"(Interpolation auf einem Raster mit Schritt 0,01 um 0,5, Standardfehler nicht bestimmt). "
                    f"Anteil der Knoten in der größten Komponente (Median) bei q = 0,5: {teile}.")


def verdikt_schwelle_live(live: dict, raster: dict) -> tuple[str, str]:
    """Gegenfälle zu Experiment 2: bei wenigen Läufen ist der Unterschied der Regeln nicht vom Rauschen zu trennen; bei Kanten liegen die Definitionen nahe beieinander."""
    unterschied = live["rang_mittel"] - live["u_mittel"]
    se = max(live["rang_se"], live["u_se"])
    text = (f"Live (L = {live['L']}, {live['laeufe']} Läufe): Rangregel {de(live['rang_mittel'], 4)} ± {de(live['rang_se'], 4)}, Schwellenwert {de(live['u_mittel'], 4)} ± {de(live['u_se'], 4)}; "
            f"der Unterschied {de(unterschied, 4)} ist {de(abs(unterschied) / se, 1)}-mal der größere Standardfehler. ")
    if raster.get("unterschied") is not None:
        text += (f"Kanten auf dem glatten Raster L = {raster['L']} ({tausender(raster['laeufe'])} Läufe): „Median der größten Komponente unter 50 %“ bei q = {de(raster['q_median'], 4)}, "
                 f"„die Hälfte der Läufe spannt“ bei q = {de(raster['q_spann'], 4)}, Unterschied {de(raster['unterschied'], 4)} in q (Interpolation auf einem Raster mit Schritt 0,01 um 0,5, Standardfehler nicht bestimmt).")
    return "info", text


# ----------------------------------------------------------------------------------------------------------------------- Experiment 3
def bruch_text(x: Fraction) -> str:
    return f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator)


def verdikt_exakt(fall: dict, summe_128: tuple[float, float] | None) -> tuple[str, str]:
    """Aufzählung kleiner Gitter. Zellen: E[k*₄] + E[k*₈] = N + 1 (exakt); Kanten: bei p = 1/2 spannt genau die Hälfte nur auf dem selbstdualen Gitter."""
    if fall["typ"] == "zellen":
        N = fall["N"]
        e4, e8 = fall["e4"], fall["e8"]
        text = (f"E[k*₄] + E[k*₈] = {bruch_text(e4)} + {bruch_text(e8)} = {bruch_text(e4 + e8)} = N + 1 = {N + 1} (exakt, {fall['R']} × {fall['C']} Zellen, Aufzählung aller "
                f"{tausender(2 ** N)} Mengen). ")
        if summe_128 is not None:
            text += (f"Für u* ist die Summe der beiden Erwartungswerte ebenfalls exakt 1; bei L = 128 gemessen {de(summe_128[0], 4)} ± {de(summe_128[1], 4)} (4er plus 8er, "
                     f"Standardfehler der Summe).")
        return "success", text
    p = fall["p_halb"]
    M = fall["M"]
    anzahl = p * 2**M
    if p == Fraction(1, 2):
        return "success", (f"{fall['R']} × {fall['C']} Knoten sind selbstdual: bei p = 1/2 spannt genau die Hälfte aller {tausender(2 ** M)} Kantenmengen "
                           f"({tausender(int(anzahl))} von {tausender(2 ** M)}), exakt.")
    return "info", (f"{fall['R']} × {fall['C']} Knoten sind nicht selbstdual: {bruch_text(p)} aller {tausender(2 ** M)} Kantenmengen spannen bei p = 1/2, nicht 1/2 "
                    f"({tausender(int(anzahl))} von {tausender(2 ** M)}).")


# ----------------------------------------------------------------------------------------------------------------------- Experiment 4
def freie_zellen(zellen: list[dict], theta: int | None = None) -> list[dict]:
    rows = [z for z in zellen if z["rand"] == "frei" and (theta is None or z["theta"] == theta)]
    return sorted(rows, key=lambda z: (z["theta"], z["L"]))


def steigung_text(wert) -> str:
    return "–" if wert is None else de(wert, 2)


def verdikt_waldbrand(zellen: list[dict], theta: int, fenster: str) -> tuple[str, str]:
    """Steigung der Brandgrößen im gewählten Fenster bei θ über die eingefrorenen L (freier Rand), Spannweite in Vielfachen des mittleren Fehlers; dazu die Spannweite
    über alle neun freien Zellen im Fenster 10 bis 100."""
    lo, hi = FENSTER_SCHLUESSEL[fenster]
    key, ekey = f"steigung_{lo}_{hi}", f"fehler_{lo}_{hi}"
    rows = [z for z in freie_zellen(zellen, theta) if z.get(key) is not None and z.get(ekey)]
    if len(rows) < 2:
        return "warning", f"Im Fenster {fenster} gibt es bei θ = {theta} nicht genug Bins mit mindestens 5 Bränden für eine Steigung."
    a = min(z[key] for z in rows)
    b = max(z[key] for z in rows)
    fehler = sum(z[ekey] for z in rows) / len(rows)
    faktor = (b - a) / fehler if fehler > 0 else float("inf")
    text = (f"Im Fenster {fenster} liegt die Steigung bei θ = {theta} zwischen {de(a, 2)} und {de(b, 2)} über L = {rows[0]['L']} bis {rows[-1]['L']} (freier Rand, "
            f"Variante A, {tausender(rows[0]['ereignisse'])} Ereignisse je Zelle, ein Zufalls-Seed je Zelle); die Spannweite {de(b - a, 3)} ist das {de(faktor, 1)}-Fache des mittleren Fehlers "
            f"{de(fehler, 4)}. ")
    alle = [z for z in freie_zellen(zellen) if z.get("steigung_10_100") is not None and z.get("fehler_10_100")]
    if alle:
        spann = max(z["steigung_10_100"] for z in alle) - min(z["steigung_10_100"] for z in alle)
        mf = sum(z["fehler_10_100"] for z in alle) / len(alle)
        g = spann / mf
        text += (f"Über alle {len(alle)} freien Zellen (θ und L zusammen) im Fenster 10 bis 100: Spannweite {de(spann, 3)}, das {de(g, 1)}-Fache des mittleren Fehlers "
                 f"{de(mf, 4)}")
        text += "; die Steigung hängt von θ und L ab." if g >= 5 else "; das ist nicht mehr als das Fünffache des Fehlers."
    return "info", text


def abbruch_text(zellen: list[dict], theta: int) -> str | None:
    """Bei steil abfallender Verteilung im Fenster 100 bis 1000 (Steigung unter −1,5 in allen freien Zellen dieses θ): Hinweis, dass die Verteilung dort abbricht."""
    rows = [z for z in freie_zellen(zellen, theta) if z.get("steigung_100_1000") is not None]
    if rows and all(z["steigung_100_1000"] < -1.5 for z in rows):
        a, b = min(z["steigung_100_1000"] for z in rows), max(z["steigung_100_1000"] for z in rows)
        n10 = [z["steigung_10_100"] for z in rows if z.get("steigung_10_100") is not None]
        return (f"Bei θ = {theta} liegt die Steigung im Fenster 10 bis 100 zwischen {de(min(n10), 2)} und {de(max(n10), 2)}, im Fenster 100 bis 1000 aber zwischen "
                f"{de(a, 2)} und {de(b, 2)}: die Verteilung bricht ab etwa Größe 100 ab.")
    return None


# ----------------------------------------------------------------------------------------------------------------------- Experiment 5
def prozent_ueber(b: dict, a: dict) -> tuple[float, float]:
    """(B/A − 1, Abstand in Standardfehlern des Unterschieds) für die Mittel der Brandgröße."""
    diff = b["mittel"] - a["mittel"]
    se = math.sqrt(b["se_iid"] ** 2 + a["se_iid"] ** 2)
    return b["mittel"] / a["mittel"] - 1, diff / se


def verdikt_geschwindigkeit(ab: dict) -> tuple[str, str]:
    """Variante B gegen A bei θ = 200, L = 64, freier Rand (eingefroren): je f das Verhältnis der Mittel der Brandgröße mit Standardfehler und das Überlappungsmaß."""
    a = ab["A_200"]
    teile = []
    for f in C.F_WERTE:
        b = ab[f"B_200_{f:g}".replace("e-0", "e-")]
        r, z = prozent_ueber(b, a)
        if b["mittel"] >= 2 * a["mittel"]:
            wirkung = f"das Mittel ist {de(b['mittel'] / a['mittel'], 1)}-mal so groß ({de(b['mittel'], 0)} gegen {de(a['mittel'], 0)})"
        else:
            wirkung = (f"das Mittel von B liegt {de(abs(r) * 100, 1)} % {'über' if r > 0 else 'unter'} A ({de(b['mittel'], 0)} gegen {de(a['mittel'], 0)}; "
                       f"{de(abs(z), 1)} Standardfehler)")
        teile.append(f"bei f = {zehnerpotenz(f)} (Maß {de(b['mass'], 3 if b['mass'] < 0.1 else 2)}) {wirkung}")
    return "info", ("Variante B gegen A (θ = 200, L = 64, freier Rand, eingefrorene Messung): " + "; ".join(teile) + ". Das Maß f · Bäume beim Zünden · Dauer ist die erwartete "
                    "Zahl weiterer Zündungen während eines Brandes (Größenordnung).")


def verdikt_geschwindigkeit_live(live: dict, referenz: dict | None) -> str:
    verh = live["verhaeltnis"]
    mittel = sum(verh) / len(verh)
    text = (f"Live (L = {C.LIVE_B_L}, θ = {C.LIVE_B_THETA}, f = {zehnerpotenz(live['f'])}, {C.LIVE_B_BRAENDE} Brände je Wiederholung, {live['wiederholungen']} Wiederholungen): "
            f"B/A = {', '.join(de(v, 2) for v in verh)} (Mittel von A eingefroren), Maß {de(live['mass'], 3)}.")
    if referenz is not None:
        text += f" Referenz auf dem Messrechner mit {referenz['wiederholungen']} Wiederholungen: Mittel {de(referenz['verhaeltnis_mittel'], 2)}, Streuung {de(referenz['verhaeltnis_sd'], 2)}."
    return text


# ----------------------------------------------------------------------------------------------------------------------- Experiment 6
def verdikt_front(r4: tuple[float, float], r8: tuple[float, float], dijkstra_max: float) -> tuple[str, str]:
    return "info", (f"Die Front ist keine Kreisscheibe: die Ankunftszeit geteilt durch die Luftlinie liegt bei 4er-Nachbarn zwischen {de(r4[0], 2)} und {de(r4[1], 2)} (Raute), "
                    f"bei 8er-Nachbarn und einem Schritt je Zelle zwischen {de(r8[0], 2)} und {de(r8[1], 2)} (Quadrat). Mit Kosten 1 und √2 (kürzester Weg, kein Zellautomat) "
                    f"ist das größte Verhältnis {de(dijkstra_max, 4)} (Grenze 1/cos(π/8) = {de(1 / math.cos(math.pi / 8), 4)}). Die Verzerrung ist ein Artefakt des Gitters.")
