"""Schwelle: wann spannt ein Gitter, wann brennt der Wald? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Zufallsgitter aus Zellen und Kanten (Perkolation) und das Waldbrandmodell von Drossel und Schwabl; sechs Experimente, Rechenzeit je Klick höchstens
etwa 10 s (Größeres ist eingefroren in data/prk_tables.json). Aufbau und Regeln: DEMO-PLAYBOOK.md (§2).

Lauffähig mit: streamlit run app.py
"""

import json
import math
import time

import numpy as np
import streamlit as st

import prk_algorithm as A
import prk_bild as G
import prk_constants as C
import prk_evaluation as E
import prk_visualization as V
from prk_layout import dunkles_design, kopf_css
from prk_presets import init_session_state_defaults, load_permalink_settings, randomize_seed, sidebar_presets, sync_query_params

st.set_page_config(page_title="Schwelle – Sebastian Hanisch", layout="wide")


# ----------------------------------------------------------------------------------------------------------------------- Daten und Rechnungen (zwischengespeichert)
@st.cache_data(show_spinner=False)
def tabellen() -> dict:
    with open(C.DATEN, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def _u_stern(art: str, L: int, n: int, seed: int):
    return A.u_stern_laeufe(art, L, n, seed)


@st.cache_data(show_spinner=False)
def _beispiel(art: str, L: int, p: float, seed: int):
    return A.beispiel_lauf(art, L, p, seed)


@st.cache_data(show_spinner=False)
def _exakt(fall: str):
    return A.exakt_fall(fall, tabellen()["exakt"])


@st.cache_data(show_spinner=False)
def _front(L: int):
    return A.front_live(L)


def live(schluessel: str, knopf: str, params: tuple, rechne, hinweis: str):
    """Rechnung hinter einem Knopf: das Ergebnis bleibt sichtbar, solange sich die Einstellungen nicht ändern; Spinner mit Hinweis, danach die Rechenzeit dieses Laufs."""
    if st.button(knopf, key=f"live_{schluessel}", help=hinweis):
        t0 = time.perf_counter()
        with st.spinner(hinweis):
            res = rechne()
        st.session_state[f"ergebnis_{schluessel}"] = {"params": params, "res": res, "sek": time.perf_counter() - t0}
    e = st.session_state.get(f"ergebnis_{schluessel}")
    if e is not None and e["params"] == params:
        st.caption(f"Rechenzeit dieses Laufs: {E.de(e['sek'], 1)} s.")
        return e["res"]
    return None


def zeige(verdikt) -> None:
    art, text = verdikt
    getattr(st, art)(text)


def de_tabelle(zeilen: list[dict]) -> None:
    st.dataframe(zeilen, hide_index=True, width="stretch")


# ----------------------------------------------------------------------------------------------------------------------- Kopf
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧩 Schwelle: wann spannt ein Gitter, wann brennt der Wald?")
st.markdown(
    """
**Perkolation** fragt, ab welchem Anteil besetzter Zellen (oder offener Kanten) ein Zufallsgitter **von oben nach unten spannt**, also ein zusammenhängender **Cluster** beide Ränder berührt. Der Wert,
bei dem das im Mittel geschieht, heißt **Schwelle**, und „Schwelle“ ist weniger eindeutig, als es klingt: Es hängt davon ab, **wie** man sie misst (Rangregel gegen Schwellenwert, Zellen gegen Kanten,
4er- gegen 8er-Nachbarn, Mittel gegen „die Hälfte der Läufe“). Das **Waldbrandmodell** von Drossel und Schwabl stellt seine Baumdichte bei festem Verhältnis θ von Wachstum zu Blitz selbst ein;
ob die **Brandgrößen** ein Potenzgesetz zeigen, hängt von θ, L und dem Fenster ab.

Direkt darunter erklärt der Expander **💬 In einfachen Worten** das Thema ohne Formeln. Weiter unten: sechs Experimente, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**. Alles sind Gitter-Modelle mit erfundenen Zufallszahlen, **keine Aussage über reale Wälder
oder Brände** und keine Beratung.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/perkolationsschwelle-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Die Demo fragt, **ab welchem Anteil besetzter Zellen** ein Zufallsgitter von oben nach unten **spannt**: Ein zusammenhängender **Cluster** berührt dann die oberste und die unterste Zeile. Dieser Kipppunkt heißt **Schwelle** (englisch Percolation Threshold). Wo er liegt, hängt davon ab, wie man ihn misst: nach Rangregel oder Schwellenwert, mit Zellen oder Kanten, mit vier oder acht Nachbarn, als Mittel oder als Punkt, an dem die Hälfte der Läufe spannt.

Im **Waldbrandmodell** wachsen Bäume nach, Blitze schlagen ein, und ein getroffener Baum brennt mit seinem ganzen Cluster ab. Die Baumdichte stellt sich bei festem Verhältnis von Wachstum zu Blitz von selbst ein. Ob die Brandgrößen ein **Potenzgesetz** zeigen, hängt von den Einstellungen ab. Alles sind erfundene Gitter mit Zufallszahlen, keine Aussage über reale Wälder.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/perkolationsschwelle-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert Schwelle", expanded=True):
    st.markdown(
        """
1. **Ein Lauf = ein Zufallsfeld.** Jede Zelle (jede Kante) bekommt eine gleichverteilte Zufallszahl $u$. Bei der Wahrscheinlichkeit $p$ sind genau die mit $u \\le p$ besetzt (offen).
2. **Schwellenwert $u^*$.** Der kleinste Wert, bei dem das Gitter spannt. „Spannt bei $p$“ heißt genau $u^* \\le p$: **ein** Lauf liefert die ganze Kurve über alle $p$. Der Anteil der Läufe mit
   $u^* \\le p$ ist der Anteil, der bei $p$ spannt.
3. **Rangregel.** Dieselben Zellen in Zufallsreihenfolge besetzen; die kleinste spannende Zahl $k^*$ gibt $k^*/N$. Rangregel und Schwellenwert unterscheiden sich im Mittel um den Faktor $(N+1)/N$.
4. **Waldbrand.** In jedem Ereignis wachsen Bäume, dann schlägt ein Blitz ein; trifft er einen Baum, brennt dessen ganzer Cluster ab. Die **Brandgröße** $s$ ist die Zahl der verbrannten Bäume je Brand.
5. **Warum man mehrere Definitionen braucht:** Auf endlichen Gittern liegen die Mittel je nach Definition unterschiedlich weit von der Literaturschwelle; die Experimente messen die Abstände.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Experiment 1: Wann spannt ein Gitter?**")
    art = st.radio("Art des Gitters", C.ARTEN, key="art", help="Zellen werden besetzt, Kanten werden geöffnet; bei 8er-Nachbarn zählen auch Diagonalen.")
    l_gitter = st.select_slider("Gitterweite L", options=C.L_WERTE, key="l_gitter", help=f"Ab L = {C.L_WERTE[C.L_WERTE.index(C.L_LIVE_MAX) + 1]} gibt es nur eingefrorene Kurven.")
    p_wert = st.slider("Wahrscheinlichkeit p", C.P_MIN, C.P_MAX, step=C.P_SCHRITT, key="p_wert", format="%.3f", help="Besetzungs- bzw. Öffnungswahrscheinlichkeit.")
    n_laeufe = st.slider("Läufe", C.LAEUFE_MIN, C.LAEUFE_MAX, step=C.LAEUFE_SCHRITT, key="n_laeufe", help="Wie viele Zufallsgitter gerechnet werden (nur Live-Rechnung).")
    seed = st.number_input("Zufalls-Seed", 0, C.SEED_MAX, key="seed_input", step=1)
    st.button("🎲 Neuer Zufalls-Seed", width="stretch", on_click=randomize_seed)
    st.markdown("**Experiment 2: Was heißt „Schwelle“?**")
    l_def = st.select_slider("Gitterweite für die Live-Messung", options=C.L_DEFINITION, key="l_def", help="Live höchstens L = 40, 300 Läufe.")
    st.markdown("**Experiment 3: Nachbarschaft und Duale**")
    exakt_fall = st.selectbox("Fall für die Aufzählung", C.EXAKT_FAELLE, key="exakt_fall")
    st.markdown("**Experimente 4 und 5: Waldbrand**")
    theta = st.select_slider("θ = Wachstum je Blitz", options=C.THETA_WERTE, key="theta", help="Verhältnis von Wachstumsversuchen zu Blitzen je Ereignis.")
    l_wald = st.select_slider("Gitterweite L des Waldes", options=C.L_WALD, key="l_wald", help=f"Live höchstens L = {C.LIVE_A_L_MAX}; größer nur eingefroren.")
    rand = st.radio("Rand", C.RAENDER, key="rand", horizontal=True, help="Frei: Ränder sind Ränder. Torus: gegenüberliegende Ränder sind verbunden.")
    fenster = st.radio("Fenster der Anpassung", C.FENSTER_NAMEN, key="fenster", help="Brandgrößen von … bis …; je Fenster eine Steigung der log-log-Verteilung.")
    f_wert = st.select_slider("Blitzrate f (Variante B)", options=C.F_WERTE, key="f_wert", format_func=E.zehnerpotenz, help="Wahrscheinlichkeit je Baum und Zeitschritt.")
    st.markdown("**Experiment 6: Gitterform**")
    front_l = st.slider("Kantenlänge der Front", C.FRONT_L_MIN, C.FRONT_L_MAX, step=2, key="front_l")

sync_query_params({"l_gitter": int(l_gitter), "p_wert": float(p_wert), "art": art, "n_laeufe": int(n_laeufe), "l_def": int(l_def), "exakt_fall": exakt_fall,
                   "theta": int(theta), "l_wald": int(l_wald), "rand": rand, "fenster": fenster, "f_wert": float(f_wert), "front_l": int(front_l), "seed_input": int(seed)})

T = tabellen()
schluessel = A.ART_SCHLUESSEL[art]
literatur = A.literaturwert(art)
art_kurz = {"zellen4": "Zellen, 4er", "zellen8": "Zellen, 8er", "kanten": "Kanten"}[schluessel]
p_gitter = [round(C.P_MIN + C.P_SCHRITT * i, 3) for i in range(int(round((C.P_MAX - C.P_MIN) / C.P_SCHRITT)) + 1)]

# ----------------------------------------------------------------------------------------------------------------------- Experiment 1
st.markdown("## 🎯 Ergebnis")
eingefroren_kurven = {f"L = {L} (eingefroren)": T["spann"][f"{schluessel}|{L}"] for L in (128, 256)}
if l_gitter <= C.L_LIVE_MAX:
    t0 = time.perf_counter()
    with st.spinner(f"Rechne {n_laeufe} Läufe auf {l_gitter} × {l_gitter} …"):
        u_stern = _u_stern(art, int(l_gitter), int(n_laeufe), int(seed))
    anteile = A.spannkurve(u_stern, p_gitter)
    k = int(np.sum(u_stern <= p_wert))
    n_eff = int(n_laeufe)
    verdikt1 = E.verdikt_spannen(art_kurz, int(l_gitter), float(p_wert), k, n_eff)
    name_kurve = f"live: L = {l_gitter}, {n_eff} Läufe"
    mittel_u = float(np.mean(u_stern))
else:
    daten = T["spann"][f"{schluessel}|{l_gitter}"]
    raster_p = min(daten["p"], key=lambda x: abs(x - p_wert))
    anteil = daten["anteil"][daten["p"].index(raster_p)]
    n_eff = int(daten["laeufe"])
    k = int(round(anteil * n_eff))
    verdikt1 = E.verdikt_spannen(art_kurz, int(l_gitter), float(raster_p), k, n_eff, eingefroren=True)
    p_gitter = daten["p"]
    anteile = daten["anteil"]
    name_kurve = f"L = {l_gitter} (eingefroren)"
    eingefroren_kurven = {n: d for n, d in eingefroren_kurven.items() if not n.startswith(f"L = {l_gitter}")}
    mittel_u = float(daten["mittel"])

m1, m2, m3 = st.columns(3)
m1.metric("Läufe, die bei p spannen", f"{k} von {n_eff}")
m2.metric("Mittel des Schwellenwerts u*", E.de(mittel_u, 4))
m3.metric("Literaturwert (numerisch)" if schluessel != "kanten" else "Literaturwert (exakt, unendliches Gitter)", E.de(literatur, 4 if schluessel != "kanten" else 1))

if l_gitter <= C.L_LIVE_MAX:
    bsp = _beispiel(art, int(l_gitter), float(p_wert), int(seed))
    if schluessel == "kanten":
        bild = G.kanten_bild(int(l_gitter), bsp["offen"], bsp["labels"], bsp["groesster"], bsp["spannende"])
        zeile = (f"Beispiellauf 1 des Zufalls-Seeds {seed}: {bsp['anzahl_offen']} Kanten offen, größte Komponente {bsp['groesste_groesse']} Knoten, "
                 f"{'spannt' if bsp['spannt'] else 'spannt nicht'} bei p = {E.de(p_wert, 3)}.")
    else:
        bild = G.zellen_bild(bsp["occ"], bsp["labels"], bsp["groesster"], bsp["spannende"])
        zeile = (f"Beispiellauf 1 des Zufalls-Seeds {seed}: {bsp['anzahl_besetzt']} von {int(l_gitter) ** 2} Zellen besetzt, größter Cluster {bsp['groesste_groesse']} Zellen, "
                 f"{'spannt' if bsp['spannt'] else 'spannt nicht'} bei p = {E.de(p_wert, 3)}.")
    spalte_bild, spalte_kurve = st.columns([1, 1.3])
    with spalte_bild:
        st.image(G.vergroessern(bild), width=420, caption="Hell: leer bzw. gesperrt; grau: besetzt bzw. offen; blau: größter Cluster; orange: spannender Cluster.")
        st.caption(zeile)
        if schluessel != "kanten" and l_gitter <= 16:
            with st.expander("Dasselbe Gitter als Text"):
                st.code(G.gitter_text(bsp["occ"], bsp["labels"] == bsp["groesster"]), language=None)
                st.caption(". leer, # besetzt, O größter Cluster.")
    with spalte_kurve:
        st.plotly_chart(V.build_spannkurve(p_gitter, anteile, name_kurve, float(p_wert), literatur, eingefroren_kurven), width="stretch", key="spannkurve")
else:
    st.plotly_chart(V.build_spannkurve(p_gitter, anteile, name_kurve, float(p_wert), literatur, eingefroren_kurven), width="stretch", key="spannkurve")
    st.caption(f"Ab L = {C.L_LIVE_MAX + 1} gibt es nur die eingefrorene Kurve; das Beispielgitter entfällt, p rastet auf das Raster der Messung (Schritt 0,01) ein.")

st.markdown("## ❓ Kernfrage: Ab welchem p spannt ein Gitter, und hängt das von der Definition ab?")
zeige(verdikt1)

st.markdown("---")

# ----------------------------------------------------------------------------------------------------------------------- Experiment 2
st.subheader("🔬 Experiment 2: Was heißt „Schwelle“? (Rangregel, Schwellenwert, Mittel, Median)")
st.caption("Eingefrorene Messung (Zellen, 4er, freier Rand, gleiche Zufallszahlen für beide Regeln); die Literaturschwelle ist numerisch bekannt und gilt für das unendliche Gitter.")
rang = T["rang"]
zeige(E.verdikt_schwelle(rang))
st.plotly_chart(V.build_abstand({k: v for k, v in rang.items() if k.isdigit()}), width="stretch", key="abstand")
de_tabelle([
    {"L": rang[k]["L"], "Läufe": rang[k]["laeufe"], "Rangregel k*/N": f"{E.de(rang[k]['rang']['mittel'], 4)} ± {E.de(rang[k]['rang']['se'], 4)}",
     "Schwellenwert u*": f"{E.de(rang[k]['schwelle']['mittel'], 4)} ± {E.de(rang[k]['schwelle']['se'], 4)}", "Streuung von u*": E.de(rang[k]["schwelle"]["sd"], 4),
     "Anteil u* ≤ Literatur": E.de(rang[k]["schwelle"]["anteil_le_ref"], 3), "Unterschied der Mittel": E.de(rang[k]["diff_mittel"], 5)}
    for k in sorted((x for x in rang if x.isdigit()), key=int)
])
zeige(E.verdikt_raster(T["raster"]))
st.markdown("**Live-Messung** (Zellen und Kanten, kleines Gitter, 300 Läufe):")
res2 = live("def", f"🧪 Live messen (L = {l_def}, {C.LAEUFE_DEFINITION} Läufe)", (int(l_def), int(seed)), lambda: A.definitionen_live(int(l_def), C.LAEUFE_DEFINITION, int(seed)),
            f"Rechnet {C.LAEUFE_DEFINITION} Läufe auf {l_def} × {l_def} (Zellen und Kanten) …")
if res2 is not None:
    zeige(E.verdikt_schwelle_live(res2, {"L": res2["L"], "laeufe": res2["laeufe"], "q_median": res2["q_median"], "q_spann": res2["q_spann"], "unterschied": res2["unterschied"]}))

st.markdown("---")

# ----------------------------------------------------------------------------------------------------------------------- Experiment 3
st.subheader("🔬 Experiment 3: Nachbarschaft und Duale (exakt, klein)")
st.caption("Aufzählung aller Mengen kleiner Gitter, keine Zufallszahlen: Zellen 3 × 3 und 4 × 4, Kanten 3 × 2, 3 × 3 und (eingefroren) 4 × 3 Knoten.")
fall = _exakt(exakt_fall)
s4, s8 = T["spann"]["zellen4|128"], T["spann"]["zellen8|128"]
summe = (s4["mittel"] + s8["mittel"], math.hypot(s4["se"], s8["se"]))
zeige(E.verdikt_exakt(fall, summe))
st.plotly_chart(V.build_exakt(fall), width="stretch", key="exakt")
if fall["typ"] == "zellen":
    N = fall["N"]
    de_tabelle([{"k": k, "4er: spannende Mengen": fall["n4"][k], "8er: spannende Mengen": fall["m8"][k], "alle Mengen": math.comb(N, k)} for k in range(N + 1) if fall["n4"][k] or fall["m8"][k]])
    st.caption(f"Dualität N₄(k) = C(N, k) − M₈(N − k) für alle k: {'gilt' if fall['dualitaet'] else 'gilt nicht'} (N = {N}).")
else:
    de_tabelle([{"offene Kanten": k, "spannende Mengen": z, "alle Mengen": math.comb(fall["M"], k)} for k, z in enumerate(fall["zaehlung"]) if z])
    st.caption(f"Spiegelung z(k) + z(M − k) = C(M, k) für alle k: {'gilt' if fall['symmetrie'] else 'gilt nicht'} (M = {fall['M']} Kanten).")

st.markdown("---")

# ----------------------------------------------------------------------------------------------------------------------- Experiment 4
st.subheader("🔬 Experiment 4: Waldbrand, gibt es ein Potenzgesetz?")
st.caption(
    f"Variante A: je Ereignis θ Wachstumsversuche, dann ein Blitz; ein getroffener Baum brennt mit seinem Cluster im selben Ereignis ab. Eingefroren: {E.tausender(T['A'][0]['ereignisse'])} Ereignisse je Zelle "
    f"(nach {E.tausender(C.EINSCHWING_EINGEFROREN)} Einschwing-Ereignissen), ein Zufalls-Seed je Zelle. Die Steigung ist eine Anpassung im Fenster, kein Test auf ein Potenzgesetz."
)
zellen_wahl = [z for z in T["A"] if z["theta"] == theta and z["rand"] == rand]
snap = T["snap"].get(str(theta))
if snap is not None:
    ziffern = np.array([[int(c) for c in zeile] for zeile in snap["zeilen"]], dtype=np.int8)
    spalte_wald, spalte_ver = st.columns([1, 1.3])
    with spalte_wald:
        st.image(G.vergroessern(G.wald_bild(ziffern), 384), width=384, caption="Hell: leer; grün: Baum; rot: der Cluster, der gleich abbrennt.")
        st.caption(f"Wald L = {snap['L']}, θ = {theta}, kurz vor einem Brand von {snap['brandgroesse']} Bäumen; Baumdichte {E.de(snap['baeume'] / snap['L'] ** 2, 2)} (eingefrorene Momentaufnahme).")
else:
    spalte_ver = st.container()
with spalte_ver:
    if zellen_wahl:
        fl, fh = E.FENSTER_SCHLUESSEL[fenster]
        st.plotly_chart(V.build_verteilung(sorted(zellen_wahl, key=lambda z: z["L"]), (fl, fh)), width="stretch", key="verteilung")
    else:
        st.info(f"Für θ = {theta} und Rand „{rand}“ gibt es keine eingefrorene Zelle (Torus: nur θ = 200 und θ = 1000 bei L = 128); live ist sie bis L = {C.LIVE_A_L_MAX} rechenbar.")
zeige(E.verdikt_waldbrand(T["A"], int(theta), fenster))
abbruch = E.abbruch_text(T["A"], int(theta))
if abbruch:
    st.info(abbruch)
if zellen_wahl:
    de_tabelle([
        {"L": z["L"], "Rand": z["rand"], "Brände": z["braende"], "mittlere Brandgröße": E.de(z["mittel"], 1), "Baumdichte beim Zünden": E.de(z["dichte_beim_zuenden"], 3),
         **{f"Steigung {lo} bis {hi}": (f"{E.de(z[f'steigung_{lo}_{hi}'], 2)} ± {E.de(z[f'fehler_{lo}_{hi}'], 2)}" if z.get(f"steigung_{lo}_{hi}") is not None else "–")
            for lo, hi in E.FENSTER_SCHLUESSEL.values()},
         "zweiter Schätzer 10 bis 100": E.steigung_text(z.get("tau2_10_100"))}
        for z in sorted(zellen_wahl, key=lambda z: z["L"])
    ])
live_a_ok = l_wald <= C.LIVE_A_L_MAX
res4 = live("a", f"🧪 Live rechnen (L = {l_wald}, θ = {theta}, {rand})", (int(l_wald), int(theta), rand, int(seed)),
            lambda: A.waldbrand_live(int(l_wald), int(theta), rand, int(seed)), f"Rechnet {E.tausender(C.LIVE_A_EREIGNISSE)} Ereignisse nach {E.tausender(C.LIVE_A_EINSCHWING)} Einschwing-Ereignissen …") if live_a_ok else None
if not live_a_ok:
    st.caption(f"Live-Rechnung nur bis L = {C.LIVE_A_L_MAX}; für L = {l_wald} gilt die eingefrorene Messung.")
if res4 is not None:
    if res4.get("mittel") is None:
        st.warning("Zu wenige Brände für eine Auswertung; Seed oder θ ändern.")
    else:
        fl, fh = E.FENSTER_SCHLUESSEL[fenster]
        sl, fe = res4.get(f"steigung_{fl}_{fh}"), res4.get(f"fehler_{fl}_{fh}")
        st.success(
            f"Live (L = {res4['L']}, θ = {res4['theta']}, {res4['rand']}, {res4['braende']} Brände aus {E.tausender(res4['ereignisse'])} Ereignissen): mittlere Brandgröße {E.de(res4['mittel'], 1)} ± {E.de(res4['se_iid'], 1)}, "
            f"Baumdichte beim Zünden {E.de(res4['dichte_beim_zuenden'], 3)}, Steigung im Fenster {fenster}: "
            f"{'–' if sl is None else E.de(sl, 2) + ' ± ' + E.de(fe, 2)} (Fehler aus zehn Blöcken; weniger Ereignisse als die eingefrorene Messung)."
        )

st.markdown("---")

# ----------------------------------------------------------------------------------------------------------------------- Experiment 5
st.subheader("🔬 Experiment 5: Gegenfall, endliche Brandgeschwindigkeit")
st.caption("Variante B: Zeitschritte, die Front rückt eine Zelle je Schritt vor, Bäume wachsen und Blitze schlagen währenddessen ein (θ = 200, L = 64, freier Rand, eingefroren).")
zeige(E.verdikt_geschwindigkeit(T["AB"]))
st.plotly_chart(V.build_ab(T["AB"], C.F_WERTE), width="stretch", key="ab")
de_tabelle([{"Variante": "A", "f": "–", "Brände": T["AB"]["A_200"]["braende"], "mittlere Brandgröße": f"{E.de(T['AB']['A_200']['mittel'], 1)} ± {E.de(T['AB']['A_200']['se_iid'], 1)}", "Überlappungsmaß": "–"}] + [
    {"Variante": "B", "f": E.zehnerpotenz(f), "Brände": T["AB"][key]["braende"], "mittlere Brandgröße": f"{E.de(T['AB'][key]['mittel'], 1)} ± {E.de(T['AB'][key]['se_iid'], 1)}",
     "Überlappungsmaß": E.de(T["AB"][key]["mass"], 3)}
    for f in C.F_WERTE for key in [f"B_200_{f:g}".replace("e-0", "e-")]
])
st.markdown(f"**Live-Anschauung** (Variante B, L = {C.LIVE_B_L}, θ = {C.LIVE_B_THETA}, {C.LIVE_B_BRAENDE} Brände je Wiederholung, höchstens {C.LIVE_B_WIEDERHOLUNGEN} Wiederholungen; A eingefroren):")
ref_f = T["live"]["B"][f"{f_wert:g}"]
res5 = live("b", f"🧪 Live rechnen (f = {E.zehnerpotenz(f_wert)})", (float(f_wert), int(seed)),
            lambda: A.geschwindigkeit_live(float(f_wert), C.LIVE_B_WIEDERHOLUNGEN, int(seed), T["live"]["A_32_200"]["mittel"]),
            f"Rechnet {C.LIVE_B_WIEDERHOLUNGEN} Wiederholungen mit je {C.LIVE_B_BRAENDE} Bränden …")
if res5 is not None:
    st.success(E.verdikt_geschwindigkeit_live(res5, ref_f))

st.markdown("---")

# ----------------------------------------------------------------------------------------------------------------------- Experiment 6
st.subheader("🔬 Experiment 6: Gitterform, die Front ist keine Kreisscheibe")
st.caption("Ein Feuer in der Mitte eines vollen Waldes, eine Zelle je Schritt; die Farbe ist der Schritt, in dem die Zelle zu brennen beginnt (Höhenlinien alle fünf Schritte).")
fr = _front(int(front_l))
zeige(E.verdikt_front(fr["r4"], fr["r8"], fr["dijkstra_max"]))
spalte_a, spalte_b = st.columns(2)
with spalte_a:
    st.plotly_chart(V.build_front(fr["ank4"], fr["ank8"]), width="stretch", key="front")
with spalte_b:
    st.plotly_chart(V.build_verhaeltnis(fr["r4"], fr["r8"], fr["dijkstra_max"]), width="stretch", key="verhaeltnis")

st.markdown("---")

# ----------------------------------------------------------------------------------------------------------------------- Grenzen
st.subheader("🚧 Wo die Annahmen enden")
r16, r128 = T["rang"]["16"], T["rang"]["128"]
a_frei = [z for z in T["A"] if z["rand"] == "frei" and z["theta"] == 200]
tor = next(z for z in T["A"] if z["rand"] == "Torus" and z["theta"] == 200)
fr128 = next(z for z in T["A"] if z["rand"] == "frei" and z["theta"] == 200 and z["L"] == 128)
ab = T["AB"]
st.markdown(
    f"""
| Annahme | Was passiert, wenn sie verletzt ist | Gemessen |
|---|---|---|
| **Schwelle = Literaturwert 0,5927 (Zellen, 4er, unendliches Gitter)** | Auf endlichen Gittern mit freiem Rand liegen die Mittel darunter; bei L = 64 und L = 128 ist der Abstand in einer einzelnen Stichprobe nicht vom Rauschen zu trennen (eine größere Stichprobe der Prüfung liegt bei L = 64 darunter). | L = {r16['L']}: Rangregel {E.de(r16['rang']['mittel'], 4)}, Schwellenwert {E.de(r16['schwelle']['mittel'], 4)}; L = {r128['L']}: {E.de(r128['rang']['mittel'], 4)} und {E.de(r128['schwelle']['mittel'], 4)} |
| **Eine Definition von „Schwelle“** | Rangregel, Schwellenwert und „Hälfte der Läufe“ geben verschiedene Zahlen. | Unterschied Rangregel − Schwellenwert {E.de(r16['diff_mittel'], 4)} bei L = {r16['L']}, {E.de(r128['diff_mittel'], 5)} bei L = {r128['L']} |
| **Kanten haben dieselbe Schwelle wie Zellen** | Kanten: ½ (exakt, unendliches Gitter); Zellen 4er 0,5927; Zellen 8er 0,4073. | 8er bei L = 128: Mittel von u* {E.de(T['site8']['128']['mittel'], 4)}; Kanten bei L = 128: {E.de(T['kanten']['ll']['128']['mittel'], 4)} |
| **Ein Zufalls-Seed je Zelle (Waldbrand)** | Streuung zwischen Zufalls-Seeds ist nicht gemessen; der Fehler der Steigung kommt aus zehn Blöcken eines Laufs. | Mittlerer Fehler im Fenster 10 bis 100: {E.de(sum(z['fehler_10_100'] for z in a_frei) / len(a_frei), 4)} (θ = 200) |
| **Freier Rand** | Der Torus liefert hier eine andere Baumdichte beim Zünden (je ein Zufalls-Seed, Standardfehler der Dichte nicht bestimmt). | L = 128, θ = 200: frei {E.de(fr128['dichte_beim_zuenden'], 3)}, Torus {E.de(tor['dichte_beim_zuenden'], 3)} |
| **Ein Brand je Ereignis (Variante A)** | Bei endlicher Geschwindigkeit überlappen die Brände; die Mittel der Brandgröße weichen ab. | f = {E.zehnerpotenz(C.F_WERTE[-1])}: Mittel {E.de(ab['B_200_2e-5']['mittel'], 0)} gegen {E.de(ab['A_200']['mittel'], 0)} bei A |
| **Steigung = Potenzgesetz** | Gerechnet wird eine Steigung im Fenster; ein Anpassungstest fehlt, und für das Modell ist keine einfache Skalierung gesichert (Grassberger 2002; Pruessner und Jensen 2002). | Steigung hängt von θ und L ab (Experiment 4) |
| **Gitter als Raum** | Die Front wächst als Raute bzw. Quadrat, nicht als Kreis. | Experiment 6 |

**Annahmen, Grenzen, bekannte Probleme.**
Alle Zahlen kommen von Zufallsgittern und Zufallswäldern mit dem Zufallszahlenerzeuger SplitMix64; „spannt“ heißt: ein Cluster berührt die oberste und die unterste Zeile. Die Läufe der Perkolation zählen als unabhängig.
Die Literaturwerte gelten für das unendliche Gitter (Quellen im Formelteil): 0,592746 für 4er-Zellen ist nur numerisch bekannt, 0,407254 für 8er ist 1 minus dieser Wert, ½ für Kanten ist bewiesen (Satz von Kesten).
Das Waldbrandmodell ist ein Gittermodell und sagt **nichts über reale Wälder oder Brände**; die Demo gibt keine Empfehlung für den Brandschutz. Daten und Modelle sind erfunden.
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/perkolationsschwelle-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben ist ein Gitter mit $N$ Zellen (oder Kanten), jede mit einer gleichverteilten Zufallszahl $u_i$; bei der Wahrscheinlichkeit $p$ ist eine Zelle besetzt, wenn $u_i \le p$. Gesucht sind der Wert, ab dem das Gitter von oben nach unten spannt, und im Waldbrandmodell die Größen der Brände.

| Symbol | Bedeutung |
|---|---|
| $N$ | Zahl der Zellen (Kanten) des Gitters |
| $u_i$ | gleichverteilte Zufallszahl der Zelle (Kante) $i$ |
| $p$ | Wahrscheinlichkeit, mit der eine Zelle besetzt (eine Kante offen) ist |
| $u^*$ | Schwellenwert: kleinster Wert $u$, bei dem die Zellen mit $u_i \le u$ von oben nach unten spannen |
| $\Pr[\cdot]$, $\mathbb{E}[\cdot]$ | Wahrscheinlichkeit bzw. Erwartungswert (Mittel über viele Läufe) |
| $k^*$ | Rangregel: kleinste Zahl besetzter Zellen, bei der das Gitter spannt, wenn die Zellen in Zufallsreihenfolge besetzt werden |
| $N_4(k)$ | Zahl der $k$-elementigen Zellenmengen, die bei 4er-Nachbarn von oben nach unten spannen |
| $M_8(k)$ | Zahl der $k$-elementigen Zellenmengen, die bei 8er-Nachbarn von oben nach unten spannen (auf dem Quadrat nach einer Drehung um 90° gleich der Zahl der Mengen, die von links nach rechts spannen) |
| $k^*_4$, $k^*_8$ | $k^*$ bei 4er- bzw. 8er-Nachbarn |
| $\binom{N}{k}$ | Zahl der Möglichkeiten, $k$ von $N$ Zellen auszuwählen |
| $\theta$ | Zahl der Wachstumsversuche je Ereignis (Verhältnis von Wachstum zu Blitz) |
| $L$ | Seitenlänge des quadratischen Gitters ($L \times L$ Zellen) |
| $R$ | Knotenzahl je Seite eines Kantengitters ($R \times (R-1)$ bzw. $R \times R$ Knoten) |
| $q$ | Anteil gesperrter Kanten |
| $s$ | Brandgröße: Zahl der verbrannten Bäume eines Brandes |
| $a$, $b$ | Fenstergrenzen der Brandgrößen; $N(s \ge a)$ ist die Zahl der Brände mit Größe mindestens $a$ |
| $\hat\tau$ | zweiter Schätzer für die Steigung, aus Zählungen |
| $\theta'$ | Versuchszahl in Variante A, bei der die wirksame Wachstumswahrscheinlichkeit gleich $\theta/N$ ist |
| $f$ | Blitzrate in Variante B |
| $m$, $\bar n_{\text{Bäume}}$, $\bar d$ | Überlappungsmaß, mittlere Zahl der Bäume beim Zünden, mittlere Branddauer |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/perkolationsschwelle-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown("**Zufallsfeld und Schwellenwert.** $N$ Zellen (Kanten) mit gleichverteilten Zahlen $u_i$; bei $p$ ist Zelle $i$ besetzt, wenn $u_i \\le p$.")
    st.markdown("$$u^* = \\min\\{\\,u : \\text{die Zellen mit } u_i \\le u \\text{ spannen}\\,\\}, \\qquad \\Pr[\\text{spannt bei } p] = \\Pr[u^* \\le p]$$")
    st.markdown("**Rangregel.** $k^*$ ist die kleinste Zahl besetzter Zellen, bei der das Gitter spannt, wenn die Zellen in Zufallsreihenfolge besetzt werden. Beide Größen hängen so zusammen:")
    st.markdown("$$\\mathbb{E}[u^*] = \\frac{\\mathbb{E}[k^*]}{N+1}$$")
    st.markdown("**Duale (Zellen, Quadratgitter).** Eine Menge von $k$ besetzten Zellen spannt von oben nach unten (4er-Nachbarn) genau dann, wenn die $N-k$ übrigen Zellen keinen 8er-zusammenhängenden Weg von links nach rechts bilden; auf dem Quadrat ist die Zahl solcher Mengen nach einer Drehung um 90° gleich der der spannenden 8er-Mengen. Mit $N_4(k)$ spannenden $k$-Mengen (4er) und $M_8(k)$ (8er):")
    st.markdown("$$N_4(k) = \\binom{N}{k} - M_8(N-k), \\qquad \\mathbb{E}[k^*_4] + \\mathbb{E}[k^*_8] = N + 1$$")
    st.markdown("**Kanten.** Auf dem selbstdualen Gitter mit $R \\times (R-1)$ Knoten gilt bei $p = 1/2$ genau $\\Pr[\\text{spannt}] = 1/2$.")
    st.markdown("**Waldbrand, Variante A.** Je Ereignis $\\theta$ Versuche mit Zurücklegen; die Wachstumswahrscheinlichkeit je leerer Zelle ist")
    st.markdown("$$1 - \\left(1 - \\frac{1}{N}\\right)^{\\theta} < \\frac{\\theta}{N}$$")
    st.markdown("**Überlappungsmaß** (Variante B): erwartete Zahl weiterer Zündungen während eines Brandes,")
    st.markdown("$$m = f \\cdot \\bar{n}_{\\text{Bäume}} \\cdot \\bar{d}$$")
    st.markdown("mit der Blitzrate $f$, den Bäumen beim Zünden und der mittleren Branddauer $\\bar d$ (Größenordnung, keine exakte Wahrscheinlichkeit).")
    st.markdown("**Steigung.** Brandgrößen werden in fünf logarithmischen Bins je Dekade gezählt; die Steigung ist die Regressionsgerade von $\\log_{10}$ der Dichte über $\\log_{10} s$ im Fenster, Bins mit weniger als fünf Bränden entfallen. Fehler aus zehn Blöcken der Brände; zweiter Schätzer:")
    st.markdown("$$\\hat\\tau = 1 + \\frac{\\log_{10}\\big(N(s \\ge a)\\,/\\,N(s \\ge b)\\big)}{\\log_{10}(b/a)}$$")
    st.markdown("**Literatur.** Newman, Ziff: Phys. Rev. Lett. 85 (2000) 4104, arXiv cond-mat/0005264 (Schwelle 4er-Zellen 0,59274621(13), numerisch); "
                "Xun, Hao, Ziff, arXiv 2010.02895 (8er-Gitter als Matching-Gitter zum 4er-Gitter, Schwelle 1 minus die des 4er-Gitters); "
                "Duminil-Copin, arXiv 1712.04651 (Satz von Kesten: kritischer Punkt der Kanten auf dem Quadratgitter ½); "
                "Drossel, Schwabl: *Self-organized critical forest-fire model*, Phys. Rev. Lett. 69 (1992), hier nach Clar, Drossel, Schwabl, arXiv cond-mat/9610201; "
                "Grassberger: New J. Phys. 4 (2002) 17, arXiv cond-mat/0202022; Pruessner, Jensen: *Broken scaling in the forest-fire model* (2002), arXiv cond-mat/0201306.")

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
