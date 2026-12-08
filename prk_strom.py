"""SplitMix64 als Vektorstrom: dieselbe Folge wie `prk_rng.SplitMix64`, aber blockweise als numpy-Vektoren (schnelle Läufe).

Die k-te Ausgabe (k ab 1) hängt nur vom Zähler ab: Mischung von (Zufalls-Seed + k * GAMMA) modulo 2^64. Darum lässt sich ein Block
beliebiger Länge ohne Schleife erzeugen, und `Strom(seed).u64(n)` ist gleich den ersten n Ausgaben von `SplitMix64(seed).next_u64()`
(Test: tests/test_strom.py, Handbeispiel E des Plans). Kein `hash()`, kein `numpy.random`: gleiche Zufalls-Seeds geben auf jeder
Plattform dieselben Folgen. Ein Lauf eines Experiments bekommt einen eigenen Zufalls-Seed oder einen eigenen Zählerbereich."""

import numpy as np

MASK64 = (1 << 64) - 1
GAMMA_INT = 0x9E3779B97F4A7C15
_GAMMA = np.uint64(GAMMA_INT)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)


def misch(z: np.ndarray) -> np.ndarray:
    """Die Mischfunktion von SplitMix64 auf einem uint64-Vektor (Überläufe sind gewollt: Rechnung modulo 2^64)."""
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * _M1
        z = (z ^ (z >> np.uint64(27))) * _M2
        return z ^ (z >> np.uint64(31))


def block_u64(seed: int, k0: int, n: int) -> np.ndarray:
    """Ausgaben k0+1 bis k0+n der Folge zum Zufalls-Seed als uint64-Vektor."""
    k = np.arange(k0 + 1, k0 + n + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = np.uint64(seed & MASK64) + k * _GAMMA
    return misch(z)


class Strom:
    """Fortlaufender Vektorstrom; `u64`, `random` und `below` ziehen der Reihe nach aus derselben Folge wie die Klasse SplitMix64."""

    def __init__(self, seed: int, zaehler: int = 0):
        self.seed = seed & MASK64
        self.zaehler = zaehler

    def u64(self, n: int) -> np.ndarray:
        out = block_u64(self.seed, self.zaehler, n)
        self.zaehler += n
        return out

    def random(self, n: int) -> np.ndarray:
        """n Zahlen gleichverteilt in [0, 1) mit 53 Bit (wie SplitMix64.random)."""
        return (self.u64(n) >> np.uint64(11)).astype(np.float64) / float(1 << 53)

    def below(self, m: int, n: int) -> np.ndarray:
        """n Ganzzahlen in 0..m-1 (Rest der Division wie SplitMix64.below)."""
        return (self.u64(n) % np.uint64(m)).astype(np.int64)

    # ---- einzelne Werte (reine Python-Ganzzahlen, ohne numpy-Aufwand)
    def u64_1(self) -> int:
        self.zaehler += 1
        z = (self.seed + self.zaehler * GAMMA_INT) & MASK64
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return z ^ (z >> 31)

    def random_1(self) -> float:
        return (self.u64_1() >> 11) / float(1 << 53)

    def below_1(self, m: int) -> int:
        return self.u64_1() % m


def lauf_strom(seed: int, lauf: int, n: int) -> Strom:
    """Strom für Lauf Nummer `lauf` (ab 0), der den Zählerbereich lauf*n+1 bis (lauf+1)*n des Zufalls-Seeds benutzt: die Läufe überlappen nicht."""
    return Strom(seed, lauf * n)
