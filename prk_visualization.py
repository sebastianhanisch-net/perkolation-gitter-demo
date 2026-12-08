"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben.

Jede Abbildung bekommt in der App eine Textzeile mit den Zahlen (die Farbe allein trägt nichts); gestrichelte graue Linien sind Referenzen (Literatur, Theorie)."""

import math

import numpy as np
import plotly.graph_objects as go

import prk_constants as C


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_spannkurve(p_werte, anteile, name: str, p_marke: float, literatur: float, eingefroren: dict | None = None) -> go.Figure:
    """Anteil der Läufe, die bei p spannen: live (dick) und eingefroren für L = 128 und 256 (dünn); senkrecht die Literaturschwelle, gepunktet der gewählte p-Wert."""
    fig = go.Figure()
    for (label, daten), farbe in zip((eingefroren or {}).items(), ("rgba(120,120,120,0.9)", "rgba(80,80,80,0.9)")):
        fig.add_trace(go.Scatter(x=daten["p"], y=daten["anteil"], mode="lines", name=label, line=dict(color=farbe, width=1.5, dash="dot"),
                                 hovertemplate="p = %{x:.3f}: %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=list(p_werte), y=list(anteile), mode="lines+markers", name=name, line=dict(color=C.FARBE_LINIE, width=3),
                             hovertemplate="p = %{x:.3f}: %{y:.3f}<extra></extra>"))
    fig.add_vline(x=literatur, line=dict(color="rgba(150,150,150,0.9)", dash="dash"), annotation_text=f"Literatur {literatur:g}".replace(".", ","), annotation_position="top left")
    fig.add_vline(x=p_marke, line=dict(color=C.FARBE_LINIE_2, width=2), annotation_text="gewähltes p", annotation_position="top right")
    fig.update_xaxes(title_text="Besetzungs- bzw. Öffnungswahrscheinlichkeit p")
    fig.update_yaxes(title_text="Anteil der Läufe, die spannen", range=[-0.02, 1.02])
    return _base(fig)


def build_abstand(rang: dict) -> go.Figure:
    """Abstand der Mittel zur Literaturschwelle gegen L: Rangregel k*/N gegen Schwellenwert u* (Experiment 2)."""
    xs = [rang[k]["L"] for k in sorted(rang, key=int)]
    ref = C.P_SCHWELLE_4
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=[rang[str(L)]["rang"]["mittel"] - ref for L in xs], error_y=dict(type="data", array=[rang[str(L)]["rang"]["se"] for L in xs]),
                             mode="lines+markers", name="Rangregel k*/N", line=dict(color=C.FARBE_LINIE_2, width=3), hovertemplate="L = %{x}: %{y:.4f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=xs, y=[rang[str(L)]["schwelle"]["mittel"] - ref for L in xs], error_y=dict(type="data", array=[rang[str(L)]["schwelle"]["se"] for L in xs]),
                             mode="lines+markers", name="Schwellenwert u*", line=dict(color=C.FARBE_LINIE, width=3), hovertemplate="L = %{x}: %{y:.4f}<extra></extra>"))
    fig.add_hline(y=0, line=dict(color="rgba(150,150,150,0.9)", dash="dash"))
    fig.update_xaxes(title_text="Gitterweite L", type="log", tickvals=xs, ticktext=[str(x) for x in xs])
    fig.update_yaxes(title_text="Mittel − Literaturschwelle")
    return _base(fig)


def build_exakt(fall: dict) -> go.Figure:
    """Zählung der Aufzählung: Zellen = spannende Mengen je Größe k (4er) und 8er gespiegelt; Kanten = spannende Mengen je Zahl offener Kanten."""
    fig = go.Figure()
    if fall["typ"] == "zellen":
        N = fall["N"]
        ks = list(range(N + 1))
        fig.add_trace(go.Bar(x=ks, y=[fall["n4"][k] for k in ks], name="4er: spannende Mengen mit k Zellen", marker_color=C.FARBE_LINIE))
        fig.add_trace(go.Bar(x=ks, y=[math.comb(N, k) - fall["m8"][N - k] for k in ks], name="Gesamtzahl minus 8er-Zahl des Komplements", marker_color=C.FARBE_LINIE_2,
                             opacity=0.55))
        fig.update_xaxes(title_text="Anzahl besetzter Zellen k")
        fig.update_yaxes(title_text="Anzahl spannender Mengen")
        fig.update_layout(barmode="overlay")
    else:
        M = fall["M"]
        ks = list(range(M + 1))
        fig.add_trace(go.Bar(x=ks, y=fall["zaehlung"], name="spannende Mengen", marker_color=C.FARBE_LINIE))
        fig.add_trace(go.Scatter(x=ks, y=[math.comb(M, k) for k in ks], mode="lines", name="alle Mengen", line=dict(color="rgba(150,150,150,0.9)", dash="dot")))
        fig.update_xaxes(title_text="Anzahl offener Kanten")
        fig.update_yaxes(title_text="Anzahl Mengen")
    return _base(fig)


def build_verteilung(zellen: list[dict], fenster: tuple[int, int], titel: str = "Brandgröße s") -> go.Figure:
    """Verteilung der Brandgrößen (log-log, gebinnt mit 5 Bins je Dekade) für mehrere Zellen; das Fenster der Anpassung ist grau hinterlegt."""
    fig = go.Figure()
    farben = ("#4c78a8", "#e6862a", "#54a24b", "#b279a2", "#9d755d", "#e45756")
    for z, farbe in zip(zellen, farben):
        v = z["verteilung"]
        xs = [m for m, n in zip(v["mitte"], v["anzahl"]) if n > 0]
        ys = [d for d, n in zip(v["dichte"], v["anzahl"]) if n > 0]
        name = f"L = {z['L']}, θ = {z['theta']}" + (", Torus" if z.get("rand") == "Torus" else "")
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name=name, line=dict(color=farbe, width=2), marker=dict(size=5),
                                 hovertemplate="s = %{x:.1f}: %{y:.2e}<extra></extra>"))
    fig.add_vrect(x0=fenster[0], x1=fenster[1], fillcolor="rgba(150,150,150,0.15)", line_width=0, annotation_text="Fenster der Anpassung", annotation_position="top left")
    fig.update_xaxes(title_text=titel, type="log")
    fig.update_yaxes(title_text="Dichte (Brände je Größeneinheit, normiert)", type="log")
    return _base(fig, 400)


def build_ab(ab: dict, f_werte, live: dict | None = None) -> go.Figure:
    """Mittlere Brandgröße: Variante A und B bei jedem f (eingefroren, θ = 200, L = 64) mit Fehlerbalken (Standardfehler, Annahme unabhängiger Brände)."""
    namen = ["A (ein Brand je Ereignis)"] + [f"B, f = {_hoch(f)}" for f in f_werte]
    eintraege = [ab["A_200"]] + [ab[f"B_200_{f:g}".replace("e-0", "e-")] for f in f_werte]
    fig = go.Figure(go.Bar(x=namen, y=[e["mittel"] for e in eintraege], error_y=dict(type="data", array=[e["se_iid"] for e in eintraege]),
                           marker_color=[C.FARBE_LINIE] + [C.FARBE_LINIE_2] * len(f_werte), hovertemplate="%{x}: %{y:.1f}<extra></extra>"))
    fig.update_yaxes(title_text="Mittlere Brandgröße (Bäume)")
    return _base(fig)


def _hoch(f: float) -> str:
    mantisse, exponent = f"{f:e}".split("e")
    e = int(exponent)
    return f"{mantisse.rstrip('0').rstrip('.')}·10{'⁻' if e < 0 else ''}{str(abs(e)).translate(str.maketrans('0123456789', '⁰¹²³⁴⁵⁶⁷⁸⁹'))}"


def build_front(ank4: np.ndarray, ank8: np.ndarray) -> go.Figure:
    """Ankunftszeit der Front: links 4er (Raute), rechts 8er (Quadrat), gleiche Farbskala; Höhenlinien alle fünf Schritte."""
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=2, subplot_titles=("4er-Nachbarn: Raute", "8er-Nachbarn: Quadrat"), horizontal_spacing=0.08)
    zmax = float(max(ank4.max(), ank8.max()))
    for col, ank in ((1, ank4), (2, ank8)):
        fig.add_trace(go.Contour(z=ank, zmin=0, zmax=zmax, colorscale="YlOrRd", showscale=(col == 2), contours=dict(start=0, end=zmax, size=5), line=dict(width=1),
                                 colorbar=dict(title="Schritt"), hovertemplate="Zeile %{y}, Spalte %{x}: Schritt %{z}<extra></extra>"), row=1, col=col)
        fig.update_yaxes(autorange="reversed", scaleanchor=f"x{col if col > 1 else ''}", row=1, col=col)
    return _base(fig, 380)


def build_verhaeltnis(r4: tuple[float, float], r8: tuple[float, float], dijkstra_max: float) -> go.Figure:
    """Spannweite des Verhältnisses Ankunftszeit / Luftlinie je Gitterart (Balken von klein bis groß)."""
    namen = ["4er, Schritt je Zelle", "8er, Schritt je Zelle", "8er, Kosten 1 und √2 (Weg, kein Zellautomat)"]
    unten = [r4[0], r8[0], 1.0]
    oben = [r4[1], r8[1], dijkstra_max]
    fig = go.Figure(go.Bar(x=namen, y=[o - u for o, u in zip(oben, unten)], base=unten, marker_color=[C.FARBE_LINIE, C.FARBE_LINIE_2, "rgba(120,120,120,0.9)"],
                           customdata=list(zip(unten, oben)), hovertemplate="%{x}: %{customdata[0]:.3f} bis %{customdata[1]:.3f}<extra></extra>"))
    fig.add_hline(y=1.0, line=dict(color="rgba(150,150,150,0.9)", dash="dash"), annotation_text="Kreis (Verhältnis 1)", annotation_position="top left")
    fig.update_yaxes(title_text="Ankunftszeit / Luftlinie")
    return _base(fig)
