"""Bilder der Gitter als RGB-Felder (uint8): Zellen, Kanten und Wald. Reine Funktionen, kein Streamlit.

Die Farben allein tragen die Bedeutung nicht: jede Anzeige hat eine Legende und eine Textzeile mit den Zahlen (siehe app.py); für kleine Gitter gibt es
zusätzlich `gitter_text` mit Zeichen statt Farben."""

import numpy as np

import prk_constants as C


def vergroessern(bild: np.ndarray, ziel: int = 480) -> np.ndarray:
    """Ganzzahlige Vergrößerung (Pixel wiederholen, nichts glätten), so dass die längere Seite etwa `ziel` Pixel hat."""
    faktor = max(1, ziel // max(bild.shape[0], bild.shape[1]))
    return np.repeat(np.repeat(bild, faktor, axis=0), faktor, axis=1)


def zellen_bild(occ: np.ndarray, labels: np.ndarray, groesster: int, spannende: set) -> np.ndarray:
    """Zellenbild: leer hell, besetzt grau, größter Cluster blau, spannender Cluster orange (hat Vorrang vor blau)."""
    h, w = occ.shape
    bild = np.empty((h, w, 3), dtype=np.uint8)
    bild[:] = C.FARBE_LEER
    bild[occ] = C.FARBE_BESETZT
    if groesster:
        bild[labels == groesster] = C.FARBE_GROESSTER
    for etikett in spannende:
        bild[labels == etikett] = C.FARBE_SPANNT
    return bild


def kanten_bild(L: int, offen: np.ndarray, labels: np.ndarray, groesster: int, spannende: set) -> np.ndarray:
    """Kantenbild eines L x L Knotengitters: Knoten und Kanten auf einem (2L-1) x (2L-1) Raster; gesperrte Kanten bleiben hell, offene grau,
    der größte Cluster blau, der spannende orange. `offen` hat die Reihenfolge von `prk_bond.KantenGitter` (erst waagerecht, dann senkrecht)."""
    n = 2 * L - 1
    bild = np.empty((n, n, 3), dtype=np.uint8)
    bild[:] = C.FARBE_LEER
    horizontal = offen[: L * (L - 1)].reshape(L, L - 1)
    vertikal = offen[L * (L - 1):].reshape(L - 1, L)
    farbe = np.empty((n, n), dtype=np.int8)  # 0 leer, 1 grau, 2 blau, 3 orange
    farbe[:] = 0
    farbe[0::2, 0::2] = 1  # Knoten
    farbe[0::2, 1::2] = np.where(horizontal, 1, 0)
    farbe[1::2, 0::2] = np.where(vertikal, 1, 0)
    lab_knoten = labels.reshape(L, L)
    # Kanten erhalten das Etikett ihres linken bzw. oberen Knotens (beide Enden liegen in derselben Komponente, wenn die Kante offen ist)
    lab = np.zeros((n, n), dtype=np.int64)
    lab[0::2, 0::2] = lab_knoten
    lab[0::2, 1::2] = lab_knoten[:, :-1]
    lab[1::2, 0::2] = lab_knoten[:-1, :]
    gross = (lab == groesster) & (farbe > 0)
    farbe[gross] = 2
    for etikett in spannende:
        farbe[(lab == etikett) & (farbe > 0)] = 3
    for wert, rgb in ((1, C.FARBE_BESETZT), (2, C.FARBE_GROESSTER), (3, C.FARBE_SPANNT)):
        bild[farbe == wert] = rgb
    return bild


def wald_bild(gitter: np.ndarray) -> np.ndarray:
    """Waldbild: 0 leer (hell), 1 Baum (grün), 2 brennender Cluster (rot)."""
    bild = np.empty(gitter.shape + (3,), dtype=np.uint8)
    bild[:] = C.FARBE_LEER
    bild[gitter == 1] = C.FARBE_BAUM
    bild[gitter == 2] = C.FARBE_BRAND
    return bild


def gitter_text(occ: np.ndarray, groesster_maske: np.ndarray) -> str:
    """Gitter als Text: `.` leer, `#` besetzt, `O` größter Cluster (für kleine Gitter, lesbar ohne Farben)."""
    zeilen = []
    for i in range(occ.shape[0]):
        zeilen.append(" ".join("O" if groesster_maske[i, j] else ("#" if occ[i, j] else ".") for j in range(occ.shape[1])))
    return "\n".join(zeilen)
