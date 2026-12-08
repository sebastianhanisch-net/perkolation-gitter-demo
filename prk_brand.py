"""Waldbrand nach Drossel und Schwabl auf dem Gitter: Zellen leer (0), Baum (1) oder brennend (2).

Regeln: leer wird mit Wahrscheinlichkeit p zum Baum; ein Baum brennt, wenn ein 4er-Nachbar brennt, oder zündet spontan (Blitz) mit Wahrscheinlichkeit f;
eine brennende Zelle wird leer. Steuergröße ist θ = p / f. Brandgröße s = verbrannte Bäume je Brand. Zwei Varianten:

* **A „sofort“:** je Ereignis θ Wachstumsversuche an Zufallszellen **mit Zurücklegen** (je leerer Zelle wächst ein Baum mit Wahrscheinlichkeit
  1 - (1 - 1/N)^θ, etwas weniger als θ/N), dann ein Blitz an einer Zufallszelle; trifft er einen Baum, brennt dessen 4er-Cluster im selben Ereignis ab.
* **B „endliche Geschwindigkeit“:** Zeitschritte; die Brandfront rückt eine Zelle je Schritt vor, während Bäume weiter wachsen und zünden können. Ruhephasen
  ohne Feuer werden in Stücken berechnet (Wachstum je Zelle unabhängig: 1 - (1 - p)^g für g Schritte; die Zündung über ein Gefahrenbudget H ~ Exp(1), das mit
  f mal der Baumzahl je Schritt verbraucht wird); das ist in der Verteilung gleich dem Schritt-für-Schritt-Modell bis auf Terme der Ordnung f.

Zufall: SplitMix64 als Vektorstrom (`prk_strom`). Erhaltung: in jedem Lauf gilt gewachsen - verbrannt = Änderung der Baumzahl (assert)."""

import numpy as np

import prk_cluster as K
import prk_rng
import prk_strom as S


# ----------------------------------------------------------------------------------------------------------------------- Variante A
class WaldA:
    """Wald der Variante A: Zustand (Bäume, Baumzahl) und die Einheit `ereignis` (Wachstum, Blitz, Brand)."""

    def __init__(self, R: int, C: int | None = None, torus: bool = False):
        C = R if C is None else C
        self.R, self.C, self.N, self.torus = R, C, R * C, torus
        self.baeume = np.zeros(self.N, dtype=bool)
        self.gitter = self.baeume.reshape(R, C)
        self.T = 0

    def ereignis(self, wachstum: np.ndarray, blitz: int) -> tuple[int, int, int]:
        """Ein Ereignis: Bäume an den Zellen `wachstum` (mit Zurücklegen gezogen), dann Blitz an Zelle `blitz`.

        Rückgabe: (gewachsene Bäume, Brandgröße (0 ohne Brand), Baumzahl unmittelbar vor dem Brand)."""
        self.baeume[wachstum] = True
        neu = int(np.count_nonzero(self.baeume))
        gewachsen = neu - self.T
        self.T = neu
        s = 0
        if self.baeume[blitz]:
            maske = K.cluster_von(self.gitter, blitz // self.C, blitz % self.C, self.torus)
            s = int(maske.sum())
            self.gitter[maske] = False
            self.T -= s
        return gewachsen, s, self.T + s


def lauf_A(L: int, theta: int, ereignisse: int, einschwing: int, seed: int, torus: bool = False) -> dict:
    """Variante A: `einschwing` Ereignisse ohne Auswertung, dann `ereignisse` Ereignisse.

    Rückgabe: Brandgrößen (nur Brände), Baumdichte beim Zünden (je Brand), Bilanz (gewachsen, verbrannt, Änderung der Baumzahl). Prüft die Erhaltung."""
    if theta < 0:
        raise ValueError("θ muss mindestens 0 sein")
    wald = WaldA(L, torus=torus)
    N = wald.N
    strom = S.Strom(seed)
    groessen, dichten = [], []
    gewachsen = verbrannt = 0
    t_start = 0
    pro = theta + 1
    gesamt = einschwing + ereignisse
    block = max(1, 400000 // pro)
    e = 0
    while e < gesamt:
        n = min(block, gesamt - e)
        zellen = strom.below(N, n * pro).reshape(n, pro)
        for i in range(n):
            if e == einschwing:
                t_start, gewachsen, verbrannt = wald.T, 0, 0
            g, s, vor = wald.ereignis(zellen[i, :theta], int(zellen[i, theta]))
            gewachsen += g
            verbrannt += s
            if s and e >= einschwing:
                groessen.append(s)
                dichten.append(vor / N)
            e += 1
    if einschwing >= gesamt:
        t_start = wald.T
    assert gewachsen - verbrannt == wald.T - t_start, "Erhaltung verletzt (A)"
    return {"s": np.array(groessen, dtype=np.int64), "dichte": np.array(dichten), "gewachsen": gewachsen, "verbrannt": verbrannt, "dT": wald.T - t_start}


def momentaufnahme_A(L: int, theta: int, seed: int, einschwing: int, mindestgroesse: int, torus: bool = False, maximal: int = 200000):
    """Wald unmittelbar vor einem Brand von mindestens `mindestgroesse` Bäumen (nach `einschwing` Ereignissen): (Gitter mit 0/1, Maske des Brandes) oder None."""
    wald = WaldA(L, torus=torus)
    N = wald.N
    strom = S.Strom(seed)
    for e in range(einschwing + maximal):
        zellen = strom.below(N, theta + 1)
        wachstum, blitz = zellen[:theta], int(zellen[theta])
        if e >= einschwing:
            vorschau = wald.baeume.copy()
            vorschau[wachstum] = True
            if vorschau[blitz]:
                maske = K.cluster_von(vorschau.reshape(L, L), blitz // L, blitz % L, torus)
                if int(maske.sum()) >= mindestgroesse:
                    return vorschau.reshape(L, L).astype(np.int8), maske
        wald.ereignis(wachstum, blitz)
    return None


# ----------------------------------------------------------------------------------------------------------------------- Variante B
def schritt_B(g: np.ndarray, wachstum: np.ndarray, spontan: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Ein synchroner Schritt der Variante B (reine Funktion, freier Rand): brennend -> leer; Baum mit brennendem 4er-Nachbarn oder mit `spontan` -> brennend;
    leer mit `wachstum` -> Baum. Rückgabe: neues Gitter, Zahl der gezündeten Bäume (spontan mitgezählt), Zahl der gewachsenen Bäume."""
    L, C = g.shape
    brennt = g == 2
    baum = g == 1
    nachbar = np.zeros((L, C), dtype=bool)
    nachbar[1:] |= brennt[:-1]
    nachbar[:-1] |= brennt[1:]
    nachbar[:, 1:] |= brennt[:, :-1]
    nachbar[:, :-1] |= brennt[:, 1:]
    zuendet = baum & (nachbar | spontan)
    waechst = (g == 0) & wachstum
    neu = g.copy()
    neu[brennt] = 0
    neu[zuendet] = 2
    neu[waechst] = 1
    return neu, int(zuendet.sum()), int(waechst.sum())


def binomial(strom: S.Strom, n: int, f: float) -> int:
    """Binomialverteilt (n, f) durch Umkehrung der Verteilungsfunktion mit einer Zufallszahl (für kleine n·f; genau bis auf Rundung)."""
    if n <= 0 or f <= 0:
        return 0
    u = strom.random_1()
    if f >= 1:
        return n
    pk = (1.0 - f) ** n
    summe, k = pk, 0
    while u >= summe and k < n:
        pk *= (n - k) / (k + 1) * f / (1.0 - f)
        k += 1
        summe += pk
    return k


def ziehe_ohne_zuruecklegen(strom: S.Strom, kandidaten: np.ndarray, k: int) -> np.ndarray:
    """k verschiedene Elemente von `kandidaten` zufällig (teilweises Mischen); k wird auf die Zahl der Kandidaten begrenzt."""
    k = min(k, len(kandidaten))
    pool = kandidaten.copy()
    for i in range(k):
        j = i + strom.below_1(len(pool) - i)
        pool[i], pool[j] = pool[j], pool[i]
    return pool[:k]


def _spontan_maske(strom: S.Strom, g: np.ndarray, f: float) -> np.ndarray:
    maske = np.zeros(g.shape, dtype=bool)
    baeume = np.flatnonzero(g == 1)
    k = binomial(strom, len(baeume), f) if f > 0 else 0
    if k > 0:
        maske.flat[ziehe_ohne_zuruecklegen(strom, baeume, k)] = True
    return maske


def schritt_B_zufall(g: np.ndarray, p: float, f: float, strom: S.Strom) -> tuple[np.ndarray, int, int]:
    """Ein Schritt der Variante B mit gezogenem Zufall: Wachstum je leerer Zelle mit p, Blitze nach Binomial(Baumzahl, f)."""
    wachstum = strom.random(g.size).reshape(g.shape) < p if p > 0 else np.zeros(g.shape, dtype=bool)
    return schritt_B(g, wachstum, _spontan_maske(strom, g, f))


def lauf_B(L: int, theta: int, f: float, braende: int, einschwing_braende: int, seed: int) -> dict:
    """Variante B mit p = θ·f auf dem L x L Gitter (freier Rand): `einschwing_braende` Brände ohne Auswertung, dann `braende` Brände.

    Rückgabe: Brandgrößen (gezündete Bäume je Brand, Zündzelle mitgezählt), Dauer in Schritten, Baumdichte beim Zünden, Bilanz. Prüft die Erhaltung."""
    if theta < 1 or f <= 0 or theta * f > 1:
        raise ValueError("Variante B braucht θ >= 1, f > 0 und p = θ·f <= 1 (ohne Wachstum oder Blitz gibt es nie einen Brand)")
    p = theta * f
    N = L * L
    strom = S.Strom(seed)
    g = np.zeros((L, L), dtype=np.int8)
    T = 0
    gewachsen = verbrannt = 0
    t_start = None
    groessen, dichten, dauern = [], [], []
    anzahl = 0
    while anzahl < braende + einschwing_braende:
        if anzahl == einschwing_braende and t_start is None:
            t_start, gewachsen, verbrannt = T, 0, 0
        # ---- Ruhephase bis zur Zündung
        H = -prk_rng.exact_log(1.0 - strom.random_1())  # Gefahrenbudget ~ Exp(1)
        while True:
            Tn = max(T, 1)
            gmax = max(1, int(0.05 / p)) if p > 0 else 5000
            gch = min(gmax, max(1, int(0.2 * H / (f * Tn))), 20000)
            if gch > 1:
                leer = g == 0
                neu_baum = leer & (strom.random(N).reshape(L, L) < 1.0 - (1.0 - p) ** gch)
                T1 = T + int(neu_baum.sum())
                gefahr = f * gch * (T + T1) / 2.0
                if gefahr < H:
                    g[neu_baum] = 1
                    gewachsen += T1 - T
                    T = T1
                    H -= gefahr
                    continue
            # Einzelschritt mit genauer Zündprüfung
            H -= f * T
            leer = g == 0
            neu_baum = leer & (strom.random(N).reshape(L, L) < p)
            n_neu = int(neu_baum.sum())
            if H <= 0 and T > 0:
                baeume = np.flatnonzero(g == 1)
                c = int(baeume[strom.below_1(len(baeume))])
                dichten.append(T / N)
                g.flat[c] = 2
                g[neu_baum] = 1
                gewachsen += n_neu
                T += n_neu - 1
                verbrannt += 1
                break
            g[neu_baum] = 1
            gewachsen += n_neu
            T += n_neu
            if H <= 0:  # keine Bäume: Budget neu ziehen
                H = -prk_rng.exact_log(1.0 - strom.random_1())
        # ---- Brandphase
        s, dauer = 1, 0
        while (g == 2).any():
            g, zuend, wuchs = schritt_B_zufall(g, p, f, strom)
            dauer += 1
            s += zuend
            gewachsen += wuchs
            verbrannt += zuend
        T = int((g == 1).sum())
        if anzahl >= einschwing_braende:
            groessen.append(s)
            dauern.append(dauer)
        anzahl += 1
    if t_start is None:
        t_start = T
    assert (gewachsen - verbrannt) - (T - t_start) == 0, "Erhaltung verletzt (B)"
    return {
        "s": np.array(groessen, dtype=np.int64),
        "dauer": np.array(dauern),
        "dichte": np.array(dichten[einschwing_braende:]),
        "gewachsen": gewachsen,
        "verbrannt": verbrannt,
    }
