"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen; Permalink (Begrenzen und Einrasten)."""

import pytest

import prk_constants as C
import prk_presets as P


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_valid_for_their_control():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            wert = preset[key]
            assert P.begrenzen(spec, wert) == wert, (name, state_key, wert)  # kein Wert wird beim Einrasten verändert


def test_default_preset_equals_the_default_settings():
    standard = C.PRESETS["Standardfall (Voreinstellung)"]
    for key, state_key in P.PRESET_KEYS.items():
        assert standard[key] == P.SETTING_SPECS[state_key].default


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_presets_sind_paarweise_verschieden():
    zeilen = [tuple(sorted(p.items())) for p in C.PRESETS.values()]
    assert len(set(zeilen)) == len(zeilen)


def test_jedes_preset_ausser_dem_standard_aendert_etwas_gegen_den_standard():
    standard = C.PRESETS["Standardfall (Voreinstellung)"]
    for name, preset in C.PRESETS.items():
        if name != "Standardfall (Voreinstellung)":
            assert preset != standard, name


def test_live_regler_bleiben_im_rechenbudget():
    """Live-Grenzen: Kanten L = 64 mit 500 Läufen, Experiment 2 bis L = 40, Waldbrand-A-Live bis L = 64 (Rechenbudget in prk_constants)."""
    assert C.L_LIVE_MAX == 64 and C.L_DEFINITION[-1] == 40 and C.LIVE_A_L_MAX == 64 and C.LAEUFE_MAX == 500
    for preset in C.PRESETS.values():
        assert preset["ld"] <= 40


@pytest.mark.parametrize("state_key,eingabe,erwartet", [
    ("l_gitter", 100, 128), ("l_gitter", 1, 8), ("l_gitter", 10000, 256),
    ("p_wert", 0.99, 0.75), ("p_wert", 0.0, 0.40), ("p_wert", 0.5037, 0.505),
    ("n_laeufe", 120, 100), ("n_laeufe", 130, 150), ("n_laeufe", 10 ** 6, 500),
    ("front_l", 40, 41), ("front_l", 5, 21), ("front_l", 200, 61),
    ("theta", 120, 50), ("theta", 700, 1000),
    ("seed_input", -3, 0), ("seed_input", 10 ** 9, C.SEED_MAX),
])
def test_permalink_begrenzt_und_rastet_ein(state_key, eingabe, erwartet):
    assert P.begrenzen(P.SETTING_SPECS[state_key], eingabe) == pytest.approx(erwartet)


def test_permalink_unbekannte_auswahl_wird_verworfen():
    assert P.begrenzen(P.SETTING_SPECS["art"], "Hexagone") is None
    assert P.begrenzen(P.SETTING_SPECS["rand"], "Torus") == "Torus"
    assert P.begrenzen(P.SETTING_SPECS["fenster"], "1 bis 5") is None
