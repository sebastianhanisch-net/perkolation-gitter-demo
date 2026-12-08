"""Gitterform der Brandfront (Experiment 6): ein Feuer in der Mitte eines vollen Waldes, eine Zelle je Schritt.

Mit der 4er-Nachbarschaft ist die Ankunftszeit der Manhattan-Abstand (Front = Raute), mit der 8er-Nachbarschaft bei einem Schritt je Zelle der
Chebyshev-Abstand (Front = Quadrat). Das Verhältnis Ankunftszeit zu Luftlinie liegt dort zwischen 1 und √2 (4er) bzw. 1/√2 und 1 (8er). Die oft genannte
Zahl 1/cos(π/8) = 1,0824 gilt nur für den kürzesten Weg mit Kosten 1 (gerade) und √2 (diagonal): das ist eine Wegberechnung (Dijkstra), kein Zellautomat."""

import heapq
import math

import numpy as np

import prk_cluster as K


def feuerfront(L: int, acht: bool) -> np.ndarray:
    """Ankunftszeit (Schritt, in dem die Zelle zu brennen beginnt) für ein Feuer in der Mitte eines vollen L x L Waldes, freier Rand; die Zündzelle hat Zeit 0."""
    if L < 1:
        raise ValueError("L muss mindestens 1 sein")
    mitte = L // 2
    ank = np.full((L, L), -1, dtype=np.int64)
    ank[mitte, mitte] = 0
    front = np.zeros((L, L), dtype=bool)
    front[mitte, mitte] = True
    t = 0
    schritte = K.SCHRITTE_8 if acht else K.SCHRITTE_4
    while front.any():
        t += 1
        nachbar = np.zeros((L, L), dtype=bool)
        for da, db in schritte:
            # verschiebe die Front um (da, db) ohne Umlauf
            ziel = np.zeros((L, L), dtype=bool)
            ziel[max(da, 0) : L + min(da, 0), max(db, 0) : L + min(db, 0)] = front[max(-da, 0) : L + min(-da, 0), max(-db, 0) : L + min(-db, 0)]
            nachbar |= ziel
        neu = nachbar & (ank < 0)
        ank[neu] = t
        front = neu
    return ank


def verhaeltnis_zeit_luftlinie(ank: np.ndarray) -> tuple[float, float]:
    """(kleinstes, größtes) Verhältnis Ankunftszeit / Luftlinie (Abstand der Zellmitten) über alle Zellen außer der Zündzelle."""
    L = ank.shape[0]
    mitte = L // 2
    i, j = np.indices(ank.shape)
    luft = np.hypot(i - mitte, j - mitte)
    maske = luft > 0
    r = ank[maske] / luft[maske]
    return float(r.min()), float(r.max())


def kuerzeste_wege_diagonal(M: int) -> np.ndarray:
    """Kürzester Weg (Dijkstra) von der Mitte eines M x M Gitters mit 8er-Nachbarn und den Kosten 1 (gerade) und √2 (diagonal)."""
    mitte = M // 2
    dist = np.full((M, M), np.inf)
    dist[mitte, mitte] = 0.0
    hq = [(0.0, mitte, mitte)]
    while hq:
        d, i, j = heapq.heappop(hq)
        if d > dist[i, j] + 1e-12:
            continue
        for da, db in K.SCHRITTE_8:
            x, y = i + da, j + db
            if 0 <= x < M and 0 <= y < M:
                nd = d + (math.sqrt(2) if da and db else 1.0)
                if nd < dist[x, y] - 1e-12:
                    dist[x, y] = nd
                    heapq.heappush(hq, (nd, x, y))
    return dist


def oktagon_formel(M: int) -> np.ndarray:
    """Geschlossene Formel für dieselben Wege: max(|di|, |dj|) + (√2 - 1) · min(|di|, |dj|)."""
    mitte = M // 2
    i, j = np.indices((M, M))
    a, b = np.abs(i - mitte), np.abs(j - mitte)
    return np.maximum(a, b) + (math.sqrt(2) - 1) * np.minimum(a, b)


GRENZE_OKTAGON = 1 / math.cos(math.pi / 8)  # 1,0824
