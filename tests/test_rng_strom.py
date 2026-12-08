"""SplitMix64: Kopie der Vorlage, Vektorstrom gleich der Klasse (Handbeispiel E), Zählerbereiche der Läufe."""

from pathlib import Path

import numpy as np
import pytest

import prk_rng as R
import prk_strom as S

WURZEL = Path(__file__).resolve().parent.parent
VORLAGE = WURZEL.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"


def test_rng_ist_eine_kopie_der_vorlage():
    if not VORLAGE.exists():
        pytest.skip("Vorlage nicht vorhanden")
    a = (WURZEL / "prk_rng.py").read_bytes().replace(b"\r\n", b"\n")
    b = VORLAGE.read_bytes().replace(b"\r\n", b"\n")
    assert a == b


def test_erste_ausgabe_zum_seed_null_ist_der_bekannte_wert():
    """Handwert: SplitMix64 mit Zufalls-Seed 0 liefert zuerst 0xE220A8397B1DCDAF (Veröffentlichung von Vigna)."""
    assert R.SplitMix64(0).next_u64() == 0xE220A8397B1DCDAF
    assert int(S.block_u64(0, 0, 1)[0]) == 0xE220A8397B1DCDAF


@pytest.mark.parametrize("seed", [0, 1, 5, 41016])
def test_vektorstrom_gleich_klasse(seed):
    g = R.SplitMix64(seed)
    erwartet = [g.next_u64() for _ in range(1000)]
    assert [int(x) for x in S.Strom(seed).u64(1000)] == erwartet


@pytest.mark.parametrize("seed", [2, 7, 99])
def test_random_und_below_gleich_klasse(seed):
    g, s = R.SplitMix64(seed), S.Strom(seed)
    assert s.random(500).tolist() == [g.random() for _ in range(500)]
    g, s = R.SplitMix64(seed), S.Strom(seed)
    assert s.below(37, 500).tolist() == [g.below(37) for _ in range(500)]


def test_einzelwerte_gleich_vektor():
    s1, s2 = S.Strom(11), S.Strom(11)
    vektor = s1.u64(50)
    assert [s2.u64_1() for _ in range(50)] == [int(x) for x in vektor]
    s1, s2 = S.Strom(12), S.Strom(12)
    assert [s2.random_1() for _ in range(20)] == s1.random(20).tolist()
    s1, s2 = S.Strom(13), S.Strom(13)
    assert [s2.below_1(9) for _ in range(20)] == s1.below(9, 20).tolist()


def test_blockweise_ziehen_ist_dasselbe_wie_am_stueck():
    a = S.Strom(3)
    stueck = np.concatenate([a.u64(7), a.u64(1), a.u64(40)])
    assert stueck.tolist() == S.Strom(3).u64(48).tolist()


def test_laeufe_ueberlappen_nicht():
    """Lauf r benutzt die Zähler r*n+1 bis (r+1)*n: Lauf 1 ist die zweite Hälfte der ersten 2n Werte."""
    n = 25
    ganz = S.Strom(8).u64(3 * n)
    for r in range(3):
        assert S.lauf_strom(8, r, n).u64(n).tolist() == ganz[r * n:(r + 1) * n].tolist()


def test_zufallszahlen_liegen_in_null_bis_eins():
    x = S.Strom(4).random(20000)
    assert x.min() >= 0 and x.max() < 1
    assert abs(x.mean() - 0.5) < 5 * np.sqrt(1 / 12 / 20000)
