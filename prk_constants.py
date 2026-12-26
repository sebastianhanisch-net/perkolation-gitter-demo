"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets.

Rechenbudget (DEMO-PLAYBOOK §1c): höchstens 10 s je Klick (Wanduhr, ein Kern; Streamlit Cloud, Faktor 3 gegen den Messrechner angenommen, nicht erprobt), also etwa 3 s
auf dem Messrechner. Komplexität am Regler-Maximum: Experiment 1 O(Läufe · L² · log L²) (Kanten L = 64, 500 Läufe); Experiment 2 O(300 · L²) mit Vereinigen-Suchen (L = 40);
Experiment 3 O(2^N) bei N = 16 Zellen (65 536 Mengen); Experiment 4 live A mit 15 000 Ereignissen nach 7 500 Einschwing-Ereignissen (L = 64, θ = 1000, Torus);
Experiment 5 live B bei L = 32 mit 300 Bränden je Wiederholung (höchstens 2 Wiederholungen); Experiment 6 O(L²). Die gemessenen Zeiten stehen im Bericht des Baus,
tests/test_worst_case.py prüft jede Rechnung gegen ein Band von 10 s. Alles Größere ist eingefroren (data/prk_tables.json, erzeugt von tools/prk_make_tables.py)."""

from pathlib import Path

DATEN = Path(__file__).resolve().parent / "data" / "prk_tables.json"

# ------------------------------------------------------------------------------------------------ Reglerwerte
L_WERTE = (8, 16, 24, 32, 48, 64, 128, 256)  # Gitterweite in Experiment 1; ab 128 nur eingefrorene Kurven
L_LIVE_MAX = 64
P_MIN, P_MAX, P_SCHRITT, P_STANDARD = 0.40, 0.75, 0.005, 0.60
ARTEN = ("Zellen, 4er-Nachbarschaft", "Zellen, 8er-Nachbarschaft", "Kanten")
LAEUFE_MIN, LAEUFE_MAX, LAEUFE_SCHRITT, LAEUFE_STANDARD = 100, 500, 50, 200
L_DEFINITION = (16, 20, 30, 40)  # Experiment 2 (live höchstens 40)
LAEUFE_DEFINITION = 300
EXAKT_FAELLE = ("Zellen 3 × 3", "Zellen 4 × 4", "Kanten 3 × 2 Knoten", "Kanten 3 × 3 Knoten", "Kanten 4 × 3 Knoten (eingefroren)")
THETA_WERTE = (50, 200, 1000)
L_WALD = (32, 64, 128, 256)
RAENDER = ("frei", "Torus")
FENSTER_NAMEN = ("10 bis 100", "30 bis 300", "100 bis 1000")
F_WERTE = (2e-7, 2e-6, 2e-5)
FRONT_L_MIN, FRONT_L_MAX, FRONT_L_STANDARD = 21, 61, 41
SEED_MAX, SEED_STANDARD = 999999, 5

LIVE_A_EREIGNISSE = 15000  # Experiment 4 live
LIVE_A_EINSCHWING = 7500
LIVE_A_L_MAX = 64
EINSCHWING_EINGEFROREN = 20000  # Einschwing-Ereignisse der eingefrorenen Zellen (gleich EINSCHWING_A in tools/prk_make_tables.py)
LIVE_B_L = 32  # Experiment 5 live
LIVE_B_BRAENDE = 300
LIVE_B_EINSCHWING = 150
LIVE_B_WIEDERHOLUNGEN = 2
LIVE_B_THETA = 200

# ------------------------------------------------------------------------------------------------ Literatur (Newman/Ziff cond-mat/0005264; Xun/Hao/Ziff 2010.02895; Duminil-Copin 1712.04651)
P_SCHWELLE_4 = 0.592746  # Platz-Perkolation Quadratgitter, 4er, numerisch (Newman, Ziff 2000)
P_SCHWELLE_8 = 0.407254  # 8er; numerisch (Summe mit der 4er-Schwelle ist 1)
P_SCHWELLE_KANTEN = 0.5  # Kanten im unendlichen Quadratgitter, exakt (Selbstdualität)

# ------------------------------------------------------------------------------------------------ Farben (heller und dunkler Hintergrund lesbar, nicht nur Farbcode)
FARBE_LEER = (245, 245, 240)
FARBE_BESETZT = (150, 156, 164)
FARBE_GROESSTER = (31, 119, 180)
FARBE_SPANNT = (230, 134, 42)
FARBE_BAUM = (46, 125, 50)
FARBE_BRAND = (216, 67, 21)
FARBE_LINIE = "#4c78a8"
FARBE_LINIE_2 = "#e6862a"
FARBE_GRAU = "rgba(150,150,150,0.8)"

# ------------------------------------------------------------------------------------------------ Presets: jedes setzt jeden Regler (fehlende Einträge = Standardwert)
STANDARD = {"l": 32, "p": P_STANDARD, "art": ARTEN[0], "n": LAEUFE_STANDARD, "ld": 20, "ex": EXAKT_FAELLE[0], "th": 200, "lw": 64, "rd": RAENDER[0],
            "fe": FENSTER_NAMEN[0], "f": F_WERTE[0], "fl": FRONT_L_STANDARD, "seed": SEED_STANDARD}


def _preset(**aenderungen) -> dict:
    return {**STANDARD, **aenderungen}


PRESETS = {
    "Standardfall (Voreinstellung)": _preset(),
    "Unter der Schwelle (p = 0,50)": _preset(l=64, p=0.50),
    "Nahe der Schwelle (p = 0,59)": _preset(l=64, p=0.59),
    "Über der Schwelle (p = 0,70)": _preset(l=64, p=0.70),
    "8er-Nachbarn (p = 0,45)": _preset(art=ARTEN[1], p=0.45, l=48),
    "Kanten statt Zellen (p = 0,50)": _preset(art=ARTEN[2], p=0.50, l=32),
    "Waldbrand θ = 50": _preset(th=50, lw=64, fe=FENSTER_NAMEN[2]),
    "Waldbrand θ = 1000, L = 256": _preset(th=1000, lw=256),
    "Endliche Brandgeschwindigkeit (f = 2·10⁻⁵)": _preset(f=F_WERTE[2]),
}
PRESET_HELP = {
    "Standardfall (Voreinstellung)": "Zellen mit 4er-Nachbarn, L = 32, p = 0,60, 200 Läufe; Waldbrand mit θ = 200 und L = 64 (eingefroren), Gitterform 41 × 41.",
    "Unter der Schwelle (p = 0,50)": "Ein Fall ohne Effekt: bei L = 64 und p = 0,50 liegt p unter der Schwelle; die Anzeige zählt, wie viele von 200 Läufen trotzdem spannen.",
    "Nahe der Schwelle (p = 0,59)": "L = 64, p = 0,59 nahe an der Literaturschwelle 0,5927 (nur numerisch bekannt): ein Teil der Läufe spannt, ein Teil nicht.",
    "Über der Schwelle (p = 0,70)": "L = 64, p = 0,70: deutlich über der Schwelle; die Anzeige zählt, wie viele von 200 Läufen spannen.",
    "8er-Nachbarn (p = 0,45)": "Zellen mit 8er-Nachbarn (Diagonalen zählen), L = 48, p = 0,45: die Schwelle liegt dort bei etwa 0,41 statt 0,59.",
    "Kanten statt Zellen (p = 0,50)": "Kanten auf einem Gitter aus 32 × 32 Knoten, p = 0,50: die Schwelle im unendlichen Gitter ist exakt 1/2, im endlichen Quadrat spannt etwa die Hälfte.",
    "Waldbrand θ = 50": "Waldbrand mit θ = 50, L = 64 und dem Fenster 100 bis 1000 (eingefrorene Messung): die Verteilung der Brandgrößen bricht dort ab.",
    "Waldbrand θ = 1000, L = 256": "Waldbrand mit θ = 1000 auf L = 256 (eingefrorene Messung, 200 000 Ereignisse).",
    "Endliche Brandgeschwindigkeit (f = 2·10⁻⁵)": "Variante B mit f = 2·10⁻⁵ bei θ = 200: die Brände überlappen, das Mittel der Brandgröße ist mehr als doppelt so groß wie bei A.",
}
