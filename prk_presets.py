"""Permalink (Begrenzen, Einrasten), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio)."""

import random
from dataclasses import dataclass

import streamlit as st

import prk_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: object = None
    hi: object = None
    options: tuple | None = None  # für Auswahlregler: nur diese Werte sind erlaubt (Zahlen rasten auf den nächsten ein)
    step: float | None = None  # für Zahlenregler mit Schritt: der Wert wird auf das Raster gerundet


SETTING_SPECS = {
    "l_gitter": SettingSpec("l", int, C.STANDARD["l"], C.L_WERTE[0], C.L_WERTE[-1], options=C.L_WERTE),
    "p_wert": SettingSpec("p", float, C.STANDARD["p"], C.P_MIN, C.P_MAX, step=C.P_SCHRITT),
    "art": SettingSpec("art", str, C.STANDARD["art"], C.ARTEN[0], C.ARTEN[-1], options=C.ARTEN),
    "n_laeufe": SettingSpec("n", int, C.STANDARD["n"], C.LAEUFE_MIN, C.LAEUFE_MAX, step=C.LAEUFE_SCHRITT),
    "l_def": SettingSpec("ld", int, C.STANDARD["ld"], C.L_DEFINITION[0], C.L_DEFINITION[-1], options=C.L_DEFINITION),
    "exakt_fall": SettingSpec("ex", str, C.STANDARD["ex"], C.EXAKT_FAELLE[0], C.EXAKT_FAELLE[-1], options=C.EXAKT_FAELLE),
    "theta": SettingSpec("th", int, C.STANDARD["th"], C.THETA_WERTE[0], C.THETA_WERTE[-1], options=C.THETA_WERTE),
    "l_wald": SettingSpec("lw", int, C.STANDARD["lw"], C.L_WALD[0], C.L_WALD[-1], options=C.L_WALD),
    "rand": SettingSpec("rd", str, C.STANDARD["rd"], C.RAENDER[0], C.RAENDER[-1], options=C.RAENDER),
    "fenster": SettingSpec("fe", str, C.STANDARD["fe"], C.FENSTER_NAMEN[0], C.FENSTER_NAMEN[-1], options=C.FENSTER_NAMEN),
    "f_wert": SettingSpec("f", float, C.STANDARD["f"], C.F_WERTE[0], C.F_WERTE[-1], options=C.F_WERTE),
    "front_l": SettingSpec("fl", int, C.STANDARD["fl"], C.FRONT_L_MIN, C.FRONT_L_MAX, step=2),
    "seed_input": SettingSpec("seed", int, C.STANDARD["seed"], 0, C.SEED_MAX),
}
PRESET_KEYS = {"l": "l_gitter", "p": "p_wert", "art": "art", "n": "n_laeufe", "ld": "l_def", "ex": "exakt_fall", "th": "theta", "lw": "l_wald", "rd": "rand",
               "fe": "fenster", "f": "f_wert", "fl": "front_l", "seed": "seed_input"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def begrenzen(spec: SettingSpec, value):
    """Wert aus der Adresszeile auf einen gültigen Reglerwert bringen: Auswahl einrasten, Zahlen begrenzen und auf das Raster runden; None, wenn nichts passt."""
    if spec.options is not None:
        if spec.caster is str:
            return value if value in spec.options else None
        return min(spec.options, key=lambda o: abs(o - value))
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    if spec.step is not None and spec.lo is not None:
        schritte = round((value - spec.lo) / spec.step)
        value = spec.lo + schritte * spec.step
        value = min(spec.hi, value) if spec.hi is not None else value
        if spec.caster is float:
            value = round(value, 6)
        else:
            value = spec.caster(round(value))
    return value


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt und eingerastet."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            if isinstance(value, float) and value != value:  # nan
                continue
            value = begrenzen(spec, value)
            if value is not None:
                st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler: Einträge, die das Preset nicht nennt, bekommen den Standardwert (sonst passen Markierung und angezeigter Fall nicht zusammen)."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen
    Standardwert) mit dem Session State. Ein später ergänzter Regler braucht nur seinen Eintrag in SETTING_SPECS,
    dann hebt auch seine Änderung die Markierung auf (tests/test_layout.py prüft das für jeden Regler)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
