"""Unabhängige Vergleichsverfahren für die Tests (anderer Rechenweg als die Demo, nur Standardbibliothek und Brüche).

* `spannt_bits`: Spannen durch Auffüllen mit Bitoperationen auf Python-Ganzzahlen (Zellmengen als Bitmasken),
* `UF`: Vereinigen-Suchen, mit dem die Zellen einzeln besetzt werden (Rangregel, Zelle für Zelle),
* `cluster_bfs`: Breitensuche mit Warteschlange (frei und Torus),
* `kette`: Waldbrand A als exakte Markow-Kette über alle Wachstumszüge mit Zurücklegen, mit eigener Clusterfunktion auf Bitmasken."""

import itertools
from collections import deque
from fractions import Fraction

SCHRITTE4 = ((1, 0), (-1, 0), (0, 1), (0, -1))
SCHRITTE8 = SCHRITTE4 + ((1, 1), (1, -1), (-1, 1), (-1, -1))


def spannt_bits(occ: int, R: int, C: int, acht: bool) -> bool:
    """Spannt die Zellmenge `occ` (Bit i*C+j) von oben nach unten? Auffüllen mit Bitoperationen."""
    N = R * C
    voll = (1 << N) - 1
    col0 = sum(1 << (i * C) for i in range(R))
    collast = sum(1 << (i * C + C - 1) for i in range(R))
    oben = (1 << C) - 1
    unten = oben << ((R - 1) * C)

    def erweitere(r):
        e = ((r << 1) & ~col0) | ((r >> 1) & ~collast) | (r << C) | (r >> C)
        if acht:
            e |= ((r << (C + 1)) & ~col0) | ((r << (C - 1)) & ~collast) | ((r >> (C + 1)) & ~collast) | ((r >> (C - 1)) & ~col0)
        return e & voll

    erreicht = occ & oben
    while True:
        neu = erreicht | (erweitere(erreicht) & occ)
        if neu == erreicht:
            break
        erreicht = neu
    return bool(erreicht & unten)


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def rang_zelle_fuer_zelle(u, acht: bool):
    """(k*, u*) per Zelle-für-Zelle-Besetzen in der Reihenfolge der Zufallszahlen mit Vereinigen-Suchen und zwei virtuellen Knoten (oben, unten)."""
    R, C = len(u), len(u[0])
    n = R * C
    reihenfolge = sorted(range(n), key=lambda c: (u[c // C][c % C], c))
    uf = UF(n + 2)
    belegt = [False] * n
    schritte = SCHRITTE8 if acht else SCHRITTE4
    for k, c in enumerate(reihenfolge, start=1):
        belegt[c] = True
        i, j = divmod(c, C)
        if i == 0:
            uf.union(c, n)
        if i == R - 1:
            uf.union(c, n + 1)
        for da, db in schritte:
            a, b = i + da, j + db
            if 0 <= a < R and 0 <= b < C and belegt[a * C + b]:
                uf.union(c, a * C + b)
        if uf.find(n) == uf.find(n + 1):
            return k, u[i][j]
    raise AssertionError("spannt nie")


def cluster_bfs(grid, i, j, torus: bool):
    """Menge der Zellen (als Menge von Paaren) des 4er-Clusters von (i, j); Torus mit Umlauf."""
    R, C = len(grid), len(grid[0])
    gesehen = {(i, j)}
    q = deque([(i, j)])
    while q:
        a, b = q.popleft()
        for da, db in SCHRITTE4:
            x, y = a + da, b + db
            if torus:
                x %= R
                y %= C
            elif not (0 <= x < R and 0 <= y < C):
                continue
            if grid[x][y] and (x, y) not in gesehen:
                gesehen.add((x, y))
                q.append((x, y))
    return gesehen


def nachbarn(R: int, C: int, torus: bool):
    nb = []
    for i in range(R):
        for j in range(C):
            s = set()
            for da, db in SCHRITTE4:
                a, b = i + da, j + db
                if torus:
                    a %= R
                    b %= C
                elif not (0 <= a < R and 0 <= b < C):
                    continue
                if (a, b) != (i, j):
                    s.add(a * C + b)
            nb.append(sorted(s))
    return nb


def cluster_maske(zustand: int, c: int, nb) -> int:
    gesehen = 1 << c
    st = [c]
    while st:
        x = st.pop()
        for y in nb[x]:
            if zustand >> y & 1 and not gesehen >> y & 1:
                gesehen |= 1 << y
                st.append(y)
    return gesehen


def wachstumsverteilung(N: int, theta: int):
    """Wahrscheinlichkeit der Menge getroffener Zellen bei theta Zügen mit Zurücklegen (Aufzählung aller N^theta Folgen)."""
    zaehl = {}
    for folge in itertools.product(range(N), repeat=theta):
        h = 0
        for c in folge:
            h |= 1 << c
        zaehl[h] = zaehl.get(h, 0) + 1
    gesamt = N**theta
    return {h: Fraction(v, gesamt) for h, v in zaehl.items()}


def kette(R: int, C: int, theta: int, torus: bool):
    """Exakte Übergangsmatrix von Zustand nach dem Blitz zu Zustand nach dem nächsten Blitz sowie Wachstum, Verbrennung und Trefferwahrscheinlichkeit je Zustand."""
    N = R * C
    nb = nachbarn(R, C, torus)
    wd = wachstumsverteilung(N, theta)
    S = 1 << N
    P = [[Fraction(0)] * S for _ in range(S)]
    wachs = [Fraction(0)] * S
    brenn = [Fraction(0)] * S
    treffer = [Fraction(0)] * S
    for s in range(S):
        for h, ph in wd.items():
            s1 = s | h
            wachs[s] += ph * (bin(s1).count("1") - bin(s).count("1"))
            for c in range(N):
                pc = ph / N
                if s1 >> c & 1:
                    m = cluster_maske(s1, c, nb)
                    s2 = s1 & ~m
                    brenn[s] += pc * bin(m).count("1")
                    treffer[s] += pc
                else:
                    s2 = s1
                P[s][s2] += pc
    return P, wachs, brenn, treffer


def stationaer(P):
    """Stationäre Verteilung exakt (Gauß mit Brüchen)."""
    n = len(P)
    A = [[P[j][i] - (1 if i == j else 0) for j in range(n)] for i in range(n)]
    A[-1] = [Fraction(1)] * n
    b = [Fraction(0)] * (n - 1) + [Fraction(1)]
    for col in range(n):
        piv = next(r for r in range(col, n) if A[r][col] != 0)
        A[col], A[piv] = A[piv], A[col]
        b[col], b[piv] = b[piv], b[col]
        inv = 1 / A[col][col]
        A[col] = [x * inv for x in A[col]]
        b[col] *= inv
        for r in range(n):
            if r != col and A[r][col] != 0:
                f = A[r][col]
                A[r] = [x - f * y for x, y in zip(A[r], A[col])]
                b[r] -= f * b[col]
    return b


def abstand_bfs(grid, i, j):
    """Breitensuchabstand der Bäume (Wert 1) vom Baum (i, j) über 4er-Nachbarn; -1 für nicht erreichbare Zellen."""
    R, C = len(grid), len(grid[0])
    d = [[-1] * C for _ in range(R)]
    d[i][j] = 0
    q = deque([(i, j)])
    while q:
        a, b = q.popleft()
        for da, db in SCHRITTE4:
            x, y = a + da, b + db
            if 0 <= x < R and 0 <= y < C and grid[x][y] == 1 and d[x][y] < 0:
                d[x][y] = d[a][b] + 1
                q.append((x, y))
    return d
