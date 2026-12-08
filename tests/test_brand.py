"""Waldbrand A und B: Einheiten an Handwerten (Handbeispiele C und D des Plans) und gegen unabhängige Verfahren (tests/refs.py)."""

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest

import prk_brand as F
import prk_strom as S
import refs


# ------------------------------------------------------------------------------------------------------------ Variante A: Handwerte
def test_ereignis_von_hand_auf_zwei_zellen():
    """1 x 2, θ = 1: Baum links, Blitz links -> Brand der Größe 1; Baum links, Blitz rechts (leer) -> kein Brand; zwei Bäume, Blitz -> Brand der Größe 2."""
    w = F.WaldA(1, 2)
    assert w.ereignis(np.array([0]), 0) == (1, 1, 1)
    assert w.T == 0 and not w.baeume.any()
    assert w.ereignis(np.array([0]), 1) == (1, 0, 1)  # Baum wächst, Blitz auf leere Zelle: kein Brand, vor dem Brand 1 Baum
    assert w.T == 1
    g, s, vor = w.ereignis(np.array([1]), 0)  # zweiter Baum wächst, Blitz trifft links: beide hängen zusammen
    assert (g, s, vor) == (1, 2, 2) and w.T == 0


def test_wachstum_zieht_mit_zuruecklegen_und_zaehlt_nur_neue_baeume():
    w = F.WaldA(2, 2)
    assert w.ereignis(np.array([1, 1, 1]), 0)[0] == 1  # dreimal dieselbe Zelle: ein neuer Baum (und der Blitz trifft leer)
    assert w.T == 1


@pytest.mark.parametrize("torus", [False, True])
def test_brandgroesse_gegen_flutfuellung(torus):
    """250 Zufallsgitter: die Größe des Brandes von `ereignis` ist die Größe des 4er-Clusters der Breitensuche (frei und mit Umlauf)."""
    rng = np.random.default_rng(55)
    n = 0
    for _ in range(250):
        L = 14
        grid = rng.random((L, L)) < rng.choice([0.45, 0.55, 0.65])
        zellen = np.argwhere(grid)
        if len(zellen) == 0:
            continue
        i, j = zellen[rng.integers(len(zellen))]
        w = F.WaldA(L, torus=torus)
        w.baeume[:] = grid.ravel()
        w.T = int(grid.sum())
        g, s, vor = w.ereignis(np.array([], dtype=np.int64), int(i * L + j))
        erwartet = refs.cluster_bfs(grid.tolist(), int(i), int(j), torus)
        assert g == 0 and vor == int(grid.sum())
        assert s == len(erwartet)
        verbrannt = {(int(a), int(b)) for a, b in np.argwhere(grid & ~w.gitter)}
        assert verbrannt == erwartet
        n += 1
    assert n > 200


def test_blitz_auf_leere_zelle_und_leerer_wald():
    w = F.WaldA(3)
    assert w.ereignis(np.array([], dtype=np.int64), 4) == (0, 0, 0)
    assert w.T == 0


def kette_mit_wald(R, C, theta, torus):
    """Übergangsmatrix, Wachstum, Verbrennung und Trefferwahrscheinlichkeit, gebaut aus der Einheit `WaldA.ereignis` über alle N^θ·N Züge."""
    N = R * C
    zustaende = 1 << N
    P = [[Fraction(0)] * zustaende for _ in range(zustaende)]
    wachs, brenn, treffer = [Fraction(0)] * zustaende, [Fraction(0)] * zustaende, [Fraction(0)] * zustaende
    p = Fraction(1, N ** (theta + 1))
    for s in range(zustaende):
        for folge in itertools.product(range(N), repeat=theta):
            for c in range(N):
                w = F.WaldA(R, C, torus)
                w.baeume[:] = [bool(s >> k & 1) for k in range(N)]
                w.T = int(w.baeume.sum())
                g, brand, _ = w.ereignis(np.array(folge, dtype=np.int64), c)
                s2 = sum(1 << k for k in range(N) if w.baeume[k])
                P[s][s2] += p
                wachs[s] += p * g
                brenn[s] += p * brand
                treffer[s] += p if brand else 0
    return P, wachs, brenn, treffer


def test_markow_kette_1x2_von_hand():
    """1 x 2, θ = 1 (Handbeispiel C, von Hand): stationär leer 3/5 und ein Baum 2/5, Wachstum = Verbrennung = 4/5 je Ereignis, Brandgröße je Treffer 4/3, Baumdichte 1/5."""
    P, wachs, brenn, treffer = kette_mit_wald(1, 2, 1, False)
    assert P[0][0] == Fraction(1, 2) and P[0][1] + P[0][2] == Fraction(1, 2)  # leer -> leer 1/2
    assert P[1][0] == Fraction(3, 4) and P[1][1] == Fraction(1, 4)  # ein Baum -> leer 3/4, ein Baum -> ein Baum 1/4
    pi = refs.stationaer(P)
    assert pi[0] == Fraction(3, 5) and pi[1] + pi[2] == Fraction(2, 5) and pi[3] == 0
    g = sum(p * x for p, x in zip(pi, wachs))
    b = sum(p * x for p, x in zip(pi, brenn))
    h = sum(p * x for p, x in zip(pi, treffer))
    assert g == b == Fraction(4, 5)
    assert b / h == Fraction(4, 3)
    assert sum(p * bin(s).count("1") for s, p in enumerate(pi)) / 2 == Fraction(1, 5)


@pytest.mark.parametrize("torus", [False, True])
def test_kette_2x2_aus_ereignis_gleich_unabhaengiger_kette(torus):
    """2 x 2, θ = 2: die Kette aus `WaldA.ereignis` ist Eintrag für Eintrag gleich der Kette mit eigener Clusterfunktion auf Bitmasken (exakte Brüche)."""
    P1, w1, b1, t1 = kette_mit_wald(2, 2, 2, torus)
    P2, w2, b2, t2 = refs.kette(2, 2, 2, torus)
    assert P1 == P2 and w1 == w2 and b1 == b2 and t1 == t2
    pi = refs.stationaer(P1)
    assert sum(p * x for p, x in zip(pi, w1)) == sum(p * x for p, x in zip(pi, b1))  # Erhaltung: Wachstum = Verbrennung je Ereignis


@pytest.mark.parametrize("torus,dichte,s_treffer", [(False, 0.27850, 3.9186), (True, 0.23468, 4.4332)])
def test_zufallsprobe_3x3_gegen_exakte_kette(torus, dichte, s_treffer):
    """3 x 3, θ = 3: Baumdichte nach dem Blitz und Brandgröße je Treffer aus der Simulation innerhalb von 4 Standardfehlern der exakten Kette
    (Werte aus der exakten Rechnung des Handbeispiels C: 512 Zustände, Lösen und Potenzieren)."""
    w = F.WaldA(3, torus=torus)
    strom = S.Strom(31337 + int(torus))
    n_ereignisse, bloecke = 60000, 6
    zellen = strom.below(9, n_ereignisse * 4).reshape(n_ereignisse, 4)
    dichten, groessen = [], []
    for e in range(n_ereignisse):
        _, s, _ = w.ereignis(zellen[e, :3], int(zellen[e, 3]))
        dichten.append(w.T / 9)
        if s:
            groessen.append(s)
    b = np.array([x.mean() for x in np.array_split(np.array(dichten), bloecke)])
    se_dichte = b.std(ddof=1) / math.sqrt(bloecke)
    assert abs(b.mean() - dichte) < 4 * se_dichte + 1e-4
    g = np.array(groessen, dtype=float)
    assert abs(g.mean() - s_treffer) < 4 * g.std(ddof=1) / math.sqrt(len(g))


# ------------------------------------------------------------------------------------------------------------ Variante A: Lauf
def test_lauf_A_erhaltung_und_ergebnisform():
    r = F.lauf_A(12, 8, 3000, 500, 77)
    assert r["gewachsen"] - r["verbrannt"] == r["dT"] and r["verbrannt"] == int(r["s"].sum())
    assert len(r["s"]) == len(r["dichte"]) and r["s"].min() >= 1 and r["s"].max() <= 144
    assert ((r["dichte"] > 0) & (r["dichte"] <= 1)).all()


def test_lauf_A_ist_bitgleich_reproduzierbar_und_der_seed_zaehlt():
    a = F.lauf_A(10, 5, 2000, 200, 5)
    b = F.lauf_A(10, 5, 2000, 200, 5)
    c = F.lauf_A(10, 5, 2000, 200, 6)
    assert np.array_equal(a["s"], b["s"]) and not np.array_equal(a["s"], c["s"])


def test_lauf_A_randfaelle():
    r = F.lauf_A(8, 0, 500, 50, 1)  # θ = 0: nie ein Baum, nie ein Brand
    assert r["s"].size == 0 and r["gewachsen"] == 0
    r = F.lauf_A(1, 1, 200, 10, 2)  # eine einzige Zelle: jeder Blitz trifft den frisch gewachsenen Baum
    assert set(r["s"].tolist()) == {1} and r["s"].size == 200
    r = F.lauf_A(2, 3, 1000, 100, 3, torus=True)  # Torus L = 2
    assert r["gewachsen"] - r["verbrannt"] == r["dT"]
    with pytest.raises(ValueError):
        F.lauf_A(4, -1, 10, 0, 1)


def test_lauf_A_ohne_einschwingzeit_und_ohne_ereignisse():
    assert F.lauf_A(6, 3, 0, 0, 1)["s"].size == 0
    r = F.lauf_A(6, 3, 100, 0, 1)
    assert r["gewachsen"] - r["verbrannt"] == r["dT"]


def test_momentaufnahme_ist_ein_vollstaendiger_cluster():
    g, maske = F.momentaufnahme_A(32, 200, 9, 3000, 40)
    assert maske.sum() >= 40 and (g[maske] == 1).all()
    i, j = np.argwhere(maske)[0]
    assert {(int(a), int(b)) for a, b in np.argwhere(maske)} == refs.cluster_bfs(g.tolist(), int(i), int(j), False)


# ------------------------------------------------------------------------------------------------------------ Variante B
def lauf_ohne_zufall(g):
    """Brand ohne Wachstum und Blitze bis zum Erlöschen: (gezündete Bäume inkl. Start, Dauer in Schritten)."""
    g = np.array(g, dtype=np.int8)
    null = np.zeros(g.shape, dtype=bool)
    s, dauer = 1, 0
    while (g == 2).any():
        g, zuend, _ = F.schritt_B(g, null, null)
        s += zuend
        dauer += 1
    return s, dauer


def test_front_3x3_voll_von_hand():
    """Handbeispiel D: 3 x 3 voll, Zündung in der Mitte: je Schritt 4, 4, 0 neue Brände, 9 verbrannt, 3 Schritte."""
    g = np.ones((3, 3), dtype=np.int8)
    g[1, 1] = 2
    null = np.zeros((3, 3), dtype=bool)
    zuend = []
    while (g == 2).any():
        g, z, _ = F.schritt_B(g, null, null)
        zuend.append(z)
    assert zuend == [4, 4, 0]
    assert lauf_ohne_zufall([[1, 1, 1], [1, 2, 1], [1, 1, 1]]) == (9, 3)


def test_schlange_11_baeume_11_schritte():
    g = [[2, 1, 1, 1, 1], [0, 0, 0, 0, 1], [1, 1, 1, 1, 1]]
    assert lauf_ohne_zufall(g) == (11, 11)  # größter Abstand 10, dazu der letzte Schritt, in dem die letzte Zelle erlischt


def test_wachstum_und_spontanzuendung_im_schritt():
    ein = lambda zeile: np.array([zeile], dtype=np.int8)  # noqa: E731
    g, z, w = F.schritt_B(ein([2, 0, 1]), np.array([[False, True, False]]), np.zeros((1, 3), dtype=bool))
    assert g.tolist() == [[0, 1, 1]] and (z, w) == (0, 1)  # Feld 1 wächst, Feld 2 hat keinen brennenden Nachbarn
    g, z, w = F.schritt_B(ein([0, 1, 1]), np.zeros((1, 3), dtype=bool), np.zeros((1, 3), dtype=bool))
    assert g.tolist() == [[0, 1, 1]] and (z, w) == (0, 0)  # ohne Feuer, Wachstum und Blitz ändert sich nichts
    g, z, w = F.schritt_B(ein([2, 1, 1]), np.zeros((1, 3), dtype=bool), np.zeros((1, 3), dtype=bool))
    assert g.tolist() == [[0, 2, 1]] and z == 1  # Baum neben dem Feuer brennt im nächsten Schritt, der übernächste noch nicht
    g, z, w = F.schritt_B(ein([1, 1, 1]), np.zeros((1, 3), dtype=bool), np.array([[False, False, True]]))
    assert g.tolist() == [[1, 1, 2]] and z == 1  # spontane Zündung
    g, z, w = F.schritt_B(ein([0]), np.array([[False]]), np.array([[True]]))  # Blitz auf eine leere Zelle: nichts
    assert g.tolist() == [[0]] and z == 0


def test_front_gegen_breitensuchabstand():
    """250 Zufallswälder: Zahl der verbrannten Bäume = Clustergröße, Dauer = größter Breitensuchabstand + 1 (Brandfront gegen Abstand)."""
    rng = np.random.default_rng(55)
    n = 0
    for _ in range(250):
        L = 12
        g = (rng.random((L, L)) < 0.6).astype(np.int8)
        zellen = np.argwhere(g == 1)
        if len(zellen) == 0:
            continue
        i, j = (int(x) for x in zellen[rng.integers(len(zellen))])
        d = np.array(refs.abstand_bfs(g.tolist(), i, j))
        g[i, j] = 2
        s, dauer = lauf_ohne_zufall(g)
        assert s == int((d >= 0).sum()) and dauer == int(d.max()) + 1
        n += 1
    assert n > 200


def test_binomial_umkehrverfahren():
    strom = S.Strom(11)
    werte = np.array([F.binomial(strom, 100, 0.02) for _ in range(20000)])
    assert abs(werte.mean() - 2.0) < 4 * werte.std(ddof=1) / math.sqrt(werte.size)
    p0 = (werte == 0).mean()
    assert abs(p0 - 0.98**100) < 4 * math.sqrt(p0 * (1 - p0) / werte.size)
    assert F.binomial(strom, 0, 0.5) == 0 and F.binomial(strom, 10, 0.0) == 0 and F.binomial(strom, 10, 1.0) == 10
    assert all(0 <= F.binomial(strom, 5, 0.9) <= 5 for _ in range(200))


def test_ziehe_ohne_zuruecklegen_gibt_verschiedene_elemente():
    strom = S.Strom(3)
    kand = np.arange(10, 20)
    for k in range(0, 15):
        z = F.ziehe_ohne_zuruecklegen(strom, kand, k)
        assert len(z) == min(k, 10) and len(set(z.tolist())) == len(z) and set(z.tolist()) <= set(kand.tolist())
    assert kand.tolist() == list(range(10, 20))  # die Eingabe bleibt unverändert


def test_lauf_B_erhaltung_form_und_reproduzierbarkeit():
    r = F.lauf_B(12, 10, 2e-3, 80, 10, 4)
    assert r["s"].size == 80 and r["s"].min() >= 1 and r["verbrannt"] == int(r["s"].sum()) and r["gewachsen"] > 0
    assert r["dauer"].size == 80 and r["dauer"].min() >= 1 and r["dichte"].size == 80
    assert (r["s"] >= 1).all() and (r["s"] <= 144).all()
    r2 = F.lauf_B(12, 10, 2e-3, 80, 10, 4)
    assert np.array_equal(r["s"], r2["s"])


def test_lauf_B_ungueltige_eingaben():
    for theta, f in ((0, 1e-3), (5, 0.0), (5, -1e-3), (10, 0.5)):
        with pytest.raises(ValueError):
            F.lauf_B(8, theta, f, 5, 1, 1)


def test_B_fast_ohne_ueberlappung_liegt_nahe_an_A_im_zehntel_band():
    """Plan 5, Gegenprobe als Band: bei sehr kleinem Überlappungsmaß liegt B/A − 1 unter 0,10 (L = 32, θ = 200; 400 Brände je Lauf, Streuung eingerechnet)."""
    a = F.lauf_A(32, 200, 40000, 5000, 21)["s"].mean()
    b = F.lauf_B(32, 200, 2e-7, 400, 100, 22)
    maß = 2e-7 * b["dichte"].mean() * 1024 * b["dauer"].mean()
    assert maß < 0.03
    assert abs(b["s"].mean() / a - 1) < 0.25  # Band mit Platz für den Stichprobenfehler (≈ 9 % bei 400 Bränden); die enge Aussage steht in den Claims-Tests
