"""Anpassung im Bereich: Steigung der gebinnten Brandgrößen-Dichte im log-log-Bild, Fehler aus Blöcken, zweiter Schätzer.

Das ist **keine** Potenzgesetz-Prüfung (kein Maximum-Likelihood-Schätzer, kein Anpassungstest): die Steigung ist die einer Geraden durch die
log10-Dichten der Bins innerhalb eines Fensters [lo, hi]. Sie hängt von Fenster, Bin-Regel und Schätzer ab; die App sagt das dazu.

Bin-Regel: 5 Bins je Dekade, ein Bin zählt erst ab `min_count` = 5 Bränden; weniger als 3 zählende Bins geben keine Steigung (None, in der App „–“)."""

import numpy as np

FENSTER = ((10, 100), (30, 300), (100, 1000))
BINS_JE_DEKADE = 5
MIN_BRAENDE_JE_BIN = 5


def logbins(s, lo: int, hi: int, je_dekade: int = BINS_JE_DEKADE):
    """Mittelpunkte, Dichten (Brände je Größenstufe) und Zählungen der logarithmischen Bins im Fenster [lo, hi]."""
    kanten = np.unique(np.round(10 ** np.arange(np.log10(lo), np.log10(hi) + 1e-9, 1.0 / je_dekade)).astype(int))
    if len(kanten) == 1:
        kanten = np.append(kanten, kanten[-1] + 1)
    zaehl, _ = np.histogram(np.asarray(s), bins=kanten)
    dichte = zaehl / np.diff(kanten)
    mitte = np.sqrt(kanten[:-1] * (kanten[1:] - 1 + 1e-9))
    return mitte, dichte, zaehl


def steigung(s, lo: int, hi: int, min_count: int = MIN_BRAENDE_JE_BIN):
    """Steigung der Geraden durch (log10 Mitte, log10 Dichte) der Bins mit mindestens `min_count` Bränden; None bei weniger als 3 solchen Bins."""
    mitte, dichte, zaehl = logbins(s, lo, hi)
    gut = zaehl >= min_count
    if int(gut.sum()) < 3:
        return None
    return float(np.polyfit(np.log10(mitte[gut]), np.log10(dichte[gut]), 1)[0])


def steigung_mit_fehler(s, lo: int, hi: int, bloecke: int = 10):
    """(Steigung, Fehler): der Fehler ist die Standardabweichung der Steigungen aus `bloecke` aufeinanderfolgenden Blöcken der Brände, geteilt durch die Wurzel der Blockzahl.

    Blöcke mit weniger als 3 zählenden Bins gehen nicht ein (min_count = 3 im Block); gibt es weniger als 3 Blöcke, ist der Fehler None."""
    s = np.asarray(s)
    voll = steigung(s, lo, hi)
    teile = [steigung(t, lo, hi, min_count=3) for t in np.array_split(s, bloecke)]
    teile = [x for x in teile if x is not None]
    if voll is None or len(teile) < 3:
        return voll, None
    return voll, float(np.std(teile, ddof=1) / np.sqrt(len(teile)))


def zweiter_schaetzer(s, lo: int = 10, hi: int = 100, mindestens: int = 30):
    """1 + log10(N(s >= lo) / N(s >= hi)): ein zweiter Schätzer, der nur Zählungen oberhalb der Grenzen benutzt (None, wenn weniger als `mindestens` Brände s >= hi haben)."""
    s = np.asarray(s)
    n1, n2 = int((s >= lo).sum()), int((s >= hi).sum())
    if n2 < mindestens:
        return None
    return float(1 + np.log10(n1 / n2))


def mittel_mit_fehler(s) -> tuple[float, float]:
    """Mittel der Brandgröße und Standardfehler aus den Bränden als unabhängig (iid; vorsichtiger als der aus zehn Blöcken)."""
    s = np.asarray(s, dtype=float)
    return float(s.mean()), float(s.std(ddof=1) / np.sqrt(s.size))


def ueberlappungsmass(f: float, baeume: float, dauer: float) -> float:
    """Maß für die Überlappung der Brände in Variante B: f (Zündwahrscheinlichkeit je Baum und Schritt) mal Zahl der Bäume beim Zünden mal mittlere Dauer eines Brandes in Schritten."""
    return float(f * baeume * dauer)
