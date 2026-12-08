"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: laedt app.py mit den
Standardeinstellungen, klickt jeden Preset-Button und faehrt jeden Slider an seine Grenzen und prueft, dass
kein Python-Fehler auftritt - insbesondere `streamlit.errors.StreamlitDuplicateElementId` (mehrere
st.plotly_chart-Aufrufe ohne eindeutiges key= koennen zufaellig identischen Inhalt rendern und kollidieren)
und `StreamlitAPIException` bei Slidern mit berechneten Grenzen (min == max)."""

import os

from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "\u25b6"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


# ------------------------------------------------------------------------------------------------------------ Ergänzungen dieser Demo
# Jede Option jeder Auswahl, ein Zweig-Test je Schalter und die Live-Knöpfe (der Anfang der Datei ist die Vorlage des Portfolios).

import pytest  # noqa: E402

import prk_constants as C  # noqa: E402
from prk_presets import SETTING_SPECS  # noqa: E402


def _texte(at) -> str:
    return "\n".join([x.value for x in at.info] + [x.value for x in at.success] + [x.value for x in at.warning] + [x.value for x in at.caption] + [x.value for x in at.markdown])


@pytest.mark.parametrize("art", ["select_slider", "selectbox", "radio"])
def test_every_option_of_every_choice_does_not_raise(art):
    start = _fresh_app()
    widgets = [(w.key, list(SETTING_SPECS[w.key].options)) for w in getattr(start.sidebar, art)]  # Rohwerte: die Optionen des Widgets sind schon formatiert
    for key, optionen in widgets:
        at = _fresh_app()
        for option in optionen:
            getattr(at.sidebar, art)(key=key).set_value(option).run(timeout=TIMEOUT)
            assert not at.exception, (key, option, [str(e) for e in at.exception])


# ------------------------------------------------------------------------------------------------------------ Zweige je Schalter
def test_zweig_art_kanten_zeigt_kantenzeile():
    at = _fresh_app()
    at.sidebar.radio(key="art").set_value(C.ARTEN[2]).run(timeout=TIMEOUT)
    assert not at.exception
    assert "Kanten offen" in _texte(at) and "Zellen besetzt" not in _texte(at)


def test_zweig_art_zellen_zeigt_zellenzeile():
    at = _fresh_app()
    assert "Zellen besetzt" in _texte(at)


@pytest.mark.parametrize("L", [128, 256])
def test_zweig_grosses_gitter_nur_eingefroren(L):
    at = _fresh_app()
    at.sidebar.select_slider(key="l_gitter").set_value(L).run(timeout=TIMEOUT)
    assert not at.exception
    text = _texte(at)
    assert "nur die eingefrorene Kurve" in text and "(eingefrorene Messung)" in text and "Beispiellauf" not in text


def test_zweig_torus_ohne_eingefrorene_zelle_sagt_es():
    at = _fresh_app()
    at.sidebar.select_slider(key="theta").set_value(50).run(timeout=TIMEOUT)
    at.sidebar.radio(key="rand").set_value("Torus").run(timeout=TIMEOUT)
    assert not at.exception
    assert "keine eingefrorene Zelle" in _texte(at)


def test_zweig_torus_mit_eingefrorener_zelle():
    at = _fresh_app()
    at.sidebar.radio(key="rand").set_value("Torus").run(timeout=TIMEOUT)
    assert not at.exception
    assert "keine eingefrorene Zelle" not in _texte(at)


@pytest.mark.parametrize("fenster", C.FENSTER_NAMEN)
def test_zweig_fenster_steht_im_verdikt(fenster):
    at = _fresh_app()
    at.sidebar.radio(key="fenster").set_value(fenster).run(timeout=TIMEOUT)
    assert not at.exception
    assert f"Im Fenster {fenster} liegt die Steigung" in _texte(at)


@pytest.mark.parametrize("fall", C.EXAKT_FAELLE)
def test_zweig_exakt_fall(fall):
    at = _fresh_app()
    at.sidebar.selectbox(key="exakt_fall").set_value(fall).run(timeout=TIMEOUT)
    assert not at.exception
    text = _texte(at)
    assert ("N + 1" in text) if fall.startswith("Zellen") else ("Kantenmengen" in text)


# ------------------------------------------------------------------------------------------------------------ Live-Knöpfe
def test_live_knoepfe_liefern_ergebnis_und_rechenzeit():
    for schluessel, erwartung in (("live_def", "Live (L = "), ("live_a", "Live (L = "), ("live_b", "Live (L = ")):
        at = _fresh_app()
        at.button(key=schluessel).click().run(timeout=TIMEOUT)
        assert not at.exception, (schluessel, [str(e) for e in at.exception])
        text = _texte(at)
        assert erwartung in text and "Rechenzeit dieses Laufs" in text, schluessel


def test_live_ergebnis_verschwindet_bei_geaenderten_einstellungen():
    at = _fresh_app()
    at.button(key="live_def").click().run(timeout=TIMEOUT)
    assert "Rechenzeit dieses Laufs" in _texte(at)
    at.sidebar.select_slider(key="l_def").set_value(16).run(timeout=TIMEOUT)
    assert "Rechenzeit dieses Laufs" not in _texte(at)


def test_live_waldbrand_gross_ist_gesperrt_und_sagt_es():
    at = _fresh_app()
    at.sidebar.select_slider(key="l_wald").set_value(256).run(timeout=TIMEOUT)
    assert not at.exception
    assert not [b for b in at.button if b.key == "live_a"]
    assert "Live-Rechnung nur bis L = 64" in _texte(at)
