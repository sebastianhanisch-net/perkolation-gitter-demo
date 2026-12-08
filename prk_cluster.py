"""Cluster auf dem Gitter: Etiketten, Spannprüfung, größter Cluster, Umlauf am Rand (Torus).

Ein Cluster ist eine Menge besetzter Zellen, die über Nachbarn zusammenhängen: 4er-Nachbarschaft (oben, unten, links, rechts) oder 8er (dazu die
Diagonalen). „Spannt“ heißt: ein Cluster berührt die oberste und die unterste Zeile. Die Etiketten kommen aus `scipy.ndimage.label`; fehlt scipy,
rechnet eine Breitensuche in reinem Python (gleiche Ergebnisse, nur langsamer; tests/test_cluster.py vergleicht beide). `scipy.ndimage.label` kennt
keinen Umlaufrand: für den Torus werden die Etiketten gegenüberliegender Ränder nachträglich vereinigt (nur 4er-Nachbarschaft)."""

from collections import deque

import numpy as np

try:
    from scipy.ndimage import label as _scipy_label
except Exception:  # scipy fehlt oder lässt sich nicht laden: Rückfall auf die Breitensuche
    _scipy_label = None

STRUKTUR_4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
STRUKTUR_8 = np.ones((3, 3), dtype=int)
SCHRITTE_4 = ((1, 0), (-1, 0), (0, 1), (0, -1))
SCHRITTE_8 = SCHRITTE_4 + ((1, 1), (1, -1), (-1, 1), (-1, -1))


def etiketten_py(occ: np.ndarray, acht: bool = False) -> tuple[np.ndarray, int]:
    """Etiketten 1..n der Cluster (0 = leer) per Breitensuche mit Warteschlange; freier Rand. Zweites Verfahren und Rückfall ohne scipy."""
    occ = np.asarray(occ, dtype=bool)
    R, C = occ.shape
    lab = np.zeros((R, C), dtype=np.int64)
    schritte = SCHRITTE_8 if acht else SCHRITTE_4
    n = 0
    for i in range(R):
        for j in range(C):
            if occ[i, j] and lab[i, j] == 0:
                n += 1
                lab[i, j] = n
                q = deque([(i, j)])
                while q:
                    a, b = q.popleft()
                    for da, db in schritte:
                        x, y = a + da, b + db
                        if 0 <= x < R and 0 <= y < C and occ[x, y] and lab[x, y] == 0:
                            lab[x, y] = n
                            q.append((x, y))
    return lab, n


def _etiketten_frei(occ: np.ndarray, acht: bool) -> tuple[np.ndarray, int]:
    if _scipy_label is None:
        return etiketten_py(occ, acht)
    lab, n = _scipy_label(occ, structure=STRUKTUR_8 if acht else STRUKTUR_4)
    return lab, int(n)


def etiketten(occ: np.ndarray, acht: bool = False, torus: bool = False) -> tuple[np.ndarray, int]:
    """Etiketten der Cluster (0 = leer) und ihre Anzahl. Torus: gegenüberliegende Ränder hängen zusammen (nur 4er-Nachbarschaft)."""
    occ = np.asarray(occ, dtype=bool)
    lab, n = _etiketten_frei(occ, acht)
    if not torus or n == 0:
        return lab, n
    if acht:
        raise ValueError("Umlaufrand ist nur für die 4er-Nachbarschaft gebaut")
    parent = list(range(n + 1))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for rand_a, rand_b in ((lab[0, :], lab[-1, :]), (lab[:, 0], lab[:, -1])):
        for a, b in zip(rand_a.tolist(), rand_b.tolist()):
            if a and b:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    wurzel = np.array([find(a) for a in range(n + 1)], dtype=np.int64)
    return wurzel[lab], int(len(set(wurzel[1:].tolist())))


def spannt_oben_unten(occ: np.ndarray, acht: bool = False) -> bool:
    """Berührt ein Cluster die oberste und die unterste Zeile? (freier Rand)"""
    lab, n = _etiketten_frei(np.asarray(occ, dtype=bool), acht)
    if n == 0:
        return False
    marke = np.zeros(n + 1, dtype=bool)
    marke[lab[0]] = True
    marke[0] = False  # Etikett 0 ist „leer“, kein Cluster
    return bool(marke[lab[-1]].any())


def groesster_cluster(occ: np.ndarray, acht: bool = False, torus: bool = False) -> np.ndarray:
    """Maske des größten Clusters (bei Gleichstand der mit dem kleinsten Etikett); leere Maske, wenn nichts besetzt ist."""
    occ = np.asarray(occ, dtype=bool)
    lab, n = etiketten(occ, acht, torus)
    if n == 0:
        return np.zeros_like(occ)
    groessen = np.bincount(lab.ravel())
    groessen[0] = 0
    return lab == int(np.argmax(groessen))


def cluster_von(occ: np.ndarray, i: int, j: int, torus: bool = False) -> np.ndarray:
    """Maske des 4er-Clusters der besetzten Zelle (i, j); frei oder mit Umlaufrand. Das ist der Brand von Variante A des Waldbrands."""
    lab, _ = etiketten(occ, False, torus)
    if lab[i, j] == 0:
        return np.zeros_like(np.asarray(occ, dtype=bool))
    return lab == lab[i, j]
