"""Kanten-Perkolation (Bond): Knoten auf einem Gitter, jede Kante ist offen oder gesperrt.

Gitter mit R Zeilen und C Spalten von Knoten; Kanten zuerst alle waagerechten (R Zeilen mit je C - 1 Kanten), dann alle senkrechten
(R - 1 Zeilen mit je C Kanten). „Spannt“: ein Pfad offener Kanten verbindet die oberste mit der untersten Knotenzeile. Gerechnet wird
mit `scipy.sparse.csgraph.connected_components` (Rückfall: Vereinigen-Suchen in reinem Python), der Verlauf über alle q mit einem Vereinigen-Suchen in
absteigender Reihenfolge der Zufallszahlen. Selbstdual ist das Gitter mit R Zeilen und R - 1 Spalten: dort spannt bei p = 1/2 genau die Hälfte
aller Kantenmengen; bei R x R Knoten nicht."""

import numpy as np

import prk_schwelle as W
import prk_strom as S

try:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
except Exception:  # scipy fehlt: Rückfall auf Vereinigen-Suchen
    coo_matrix = None
    connected_components = None


def komponenten_py(n: int, a, b) -> np.ndarray:
    """Komponentennummern der Knoten 0..n-1 bei den Kanten (a[i], b[i]): Vereinigen-Suchen (zweites Verfahren und Rückfall ohne scipy)."""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for x, y in zip(np.asarray(a).tolist(), np.asarray(b).tolist()):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)
    return np.array([find(x) for x in range(n)], dtype=np.int64)


def _komponenten(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if connected_components is None:
        return komponenten_py(n, a, b)
    g = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(n, n))
    return connected_components(g, directed=False)[1]


class KantenGitter:
    def __init__(self, R: int, C: int):
        if R < 1 or C < 1:
            raise ValueError("Das Gitter braucht mindestens eine Zeile und eine Spalte")
        self.R, self.C = R, C
        idx = np.arange(R * C).reshape(R, C)
        self.eu = np.concatenate([idx[:, :-1].ravel(), idx[:-1, :].ravel()])
        self.ev = np.concatenate([idx[:, 1:].ravel(), idx[1:, :].ravel()])
        self.M = int(self.eu.size)
        self.knoten = R * C
        self._oben = idx[0]
        self._unten = idx[-1]

    def spannt(self, offen: np.ndarray) -> bool:
        """Verbindet ein Pfad offener Kanten (Maske der Länge M) die oberste mit der untersten Knotenzeile?"""
        offen = np.asarray(offen, dtype=bool)
        if self.R == 1:
            return True
        n = self.knoten
        oben, unten = n, n + 1
        a = np.concatenate([self.eu[offen], np.full(self.C, oben), np.full(self.C, unten)])
        b = np.concatenate([self.ev[offen], self._oben, self._unten])
        lab = _komponenten(n + 2, a, b)
        return bool(lab[oben] == lab[unten])

    def komponenten(self, offen: np.ndarray) -> np.ndarray:
        """Komponentennummer jedes Knotens (Länge R·C) bei den offenen Kanten (Maske der Länge M)."""
        offen = np.asarray(offen, dtype=bool)
        return _komponenten(self.knoten, self.eu[offen], self.ev[offen])

    def groesster_anteil(self, offen: np.ndarray) -> float:
        """Größe der größten Komponente offener Kanten als Anteil aller Knoten."""
        return float(np.bincount(self.komponenten(offen)).max()) / self.knoten

    def kritisch(self, u: np.ndarray) -> tuple[int, float]:
        """(k*, u*) für Zufallszahlen u der Kanten (Länge M): kleinste Zahl offener Kanten in der Reihenfolge der Zahlen, bei der das Gitter spannt, und ihr Wert."""
        u = np.asarray(u, dtype=float)
        rang, reihenfolge = W.rang_gitter(u)
        k = W.erste_wahr(lambda m: self.spannt(rang < m), max(self.R - 1, 0), self.M)
        if k == 0:
            return 0, 0.0
        return k, float(u[reihenfolge[k - 1]])

    def verlauf_absteigend(self, u: np.ndarray) -> tuple[np.ndarray, int]:
        """Vereinigen-Suchen mit den Kanten in absteigender Reihenfolge von u.

        Rückgabe: (größte Komponente nach m Kanten für m = 0..M als Knotenzahl, kleinstes m, bei dem das Gitter spannt). Gesperrt sind bei dem Anteil q die
        Kanten mit u < q; offen sind die m Kanten mit der größten Zahl, m = Zahl der Kanten mit u >= q."""
        u = np.asarray(u, dtype=float)
        reihenfolge = np.argsort(-u, kind="stable")
        n = self.knoten
        parent = list(range(n))
        groesse = [1] * n
        marke = [0] * n  # Bit 1: berührt die oberste Zeile, Bit 2: die unterste
        for x in self._oben.tolist():
            marke[x] |= 1
        for x in self._unten.tolist():
            marke[x] |= 2
        spann = 0 if any(m == 3 for m in marke) else None

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        groesste = np.empty(self.M + 1, dtype=np.int64)
        groesste[0] = 1
        aktuell = 1
        eu, ev = self.eu.tolist(), self.ev.tolist()
        for m, e in enumerate(reihenfolge.tolist(), start=1):
            ra, rb = find(eu[e]), find(ev[e])
            if ra != rb:
                if groesse[ra] < groesse[rb]:
                    ra, rb = rb, ra
                parent[rb] = ra
                groesse[ra] += groesse[rb]
                marke[ra] |= marke[rb]
                aktuell = max(aktuell, groesse[ra])
                if spann is None and marke[ra] == 3:
                    spann = m
            groesste[m] = aktuell
        return groesste, (self.M if spann is None else spann)


def zufallskanten(seed: int, lauf: int, gitter: KantenGitter) -> np.ndarray:
    """Zufallszahlen der Kanten für Lauf Nummer `lauf` (ab 0) zum Zufalls-Seed."""
    return S.lauf_strom(seed, lauf, gitter.M).random(gitter.M)


def laeufe_kritisch(gitter: KantenGitter, anzahl: int, seed: int, erster: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """k* und u* für `anzahl` Läufe auf dem Kantengitter."""
    ks = np.empty(anzahl)
    us = np.empty(anzahl)
    for r in range(anzahl):
        k, us[r] = gitter.kritisch(zufallskanten(seed, erster + r, gitter))
        ks[r] = k
    return ks, us


def sperranteil_kurven(gitter: KantenGitter, qs, anzahl: int, seed: int) -> dict:
    """Je Sperranteil q (Kanten unabhängig mit Wahrscheinlichkeit q gesperrt): Median der größten Komponente (Anteil der Knoten) und Spannanteil.

    Jeder Lauf liefert den ganzen q-Verlauf; je q ist die Verteilung über die Läufe die eines unabhängigen Gitters (die q-Werte sind untereinander nicht unabhängig)."""
    qs = np.asarray(qs, dtype=float)
    med_list, span_list = [], []
    groesste_je_q = np.empty((anzahl, qs.size))
    spannt_je_q = np.empty((anzahl, qs.size), dtype=bool)
    for r in range(anzahl):
        u = zufallskanten(seed, r, gitter)
        groesste, m_spann = gitter.verlauf_absteigend(u)
        u_aufsteigend = np.sort(u)
        offen = gitter.M - np.searchsorted(u_aufsteigend, qs, side="left")  # Kanten mit u >= q
        groesste_je_q[r] = groesste[offen] / gitter.knoten
        spannt_je_q[r] = offen >= m_spann
    for j in range(qs.size):
        med_list.append(float(np.median(groesste_je_q[:, j])))
        span_list.append(float(np.mean(spannt_je_q[:, j])))
    return {"q": qs.tolist(), "median_groesste": med_list, "spannanteil": span_list, "laeufe": anzahl}


def kreuzung(xs, ys, ziel: float = 0.5):
    """q, bei dem die stückweise lineare Verbindung der Punkte (xs, ys) den Wert `ziel` erstmals durchläuft; None, wenn sie ihn nie schneidet."""
    xs, ys = list(xs), list(ys)
    for i in range(len(xs) - 1):
        a, b = ys[i], ys[i + 1]
        if (a - ziel) * (b - ziel) <= 0 and a != b:
            return xs[i] + (xs[i + 1] - xs[i]) * (a - ziel) / (a - b)
    return None
