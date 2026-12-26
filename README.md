# Schwelle: wann spannt ein Gitter, wann brennt der Wald? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-perkolation-gitter-demo.streamlit.app/)**

Stück der Linie **zellularautomaten** in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Vehikel sind Zufallsgitter aus Zellen und Kanten (**Perkolation**) und das **Waldbrandmodell** von Drossel und Schwabl; die Aufgabe ist nicht, etwas zu optimieren, sondern zu messen, **wo** und **in welchem Sinn** eine Schwelle liegt. Keine Aussage über reale Wälder oder Brände, keine Empfehlung für den Brandschutz; Gitter, Zufallszahlen und Modelle sind erfunden.

## Warum dieses Problem

„Ab welchem Anteil besetzter Zellen spannt ein Zufallsgitter von oben nach unten?“ hat auf dem Quadratgitter eine bekannte Antwort für das unendliche Gitter (Zellen, 4er-Nachbarn: 0,592746, nur numerisch bekannt). Auf endlichen Gittern hängt die Antwort an **vier Entscheidungen**, die die bloße Zahl nicht mitsagt: Rangregel gegen Schwellenwert, Nachbarschaft, Zellen gegen Kanten, Mittel gegen „die Hälfte der Läufe spannt“. Die Demo misst jede einzeln; ihr Gewicht ist sehr verschieden: Die Nachbarschaft verschiebt die Schwelle um rund 0,185 (0,592746 gegen 0,407254), Zellen gegen Kanten um rund 0,09 (4er-Zellen gegen ½), Rangregel gegen Schwellenwert nur um 0,00238 bei L = 16 und 0,00007 bei L = 64 (Tabelle unten). Im Waldbrandmodell stellt sich die Baumdichte bei festem θ von selbst ein; ob die Brandgrößen ein Potenzgesetz zeigen, hängt von θ, L und dem Fenster ab.

## Befunde und Korrekturen gegenüber dem Plan

Alle Messzahlen sind mit SplitMix64 neu gerechnet (Vektorstrom, plattformfest); die Zahlen des Plans waren Erwartungen aus Vormessungen mit anderen Zufallsströmen.

* **Bei L = 64 liegt die eigene Stichprobe (20 000 Läufe) innerhalb von 2 Standardfehlern der Schwelle, eine größere Stichprobe liegt darunter.** Der Plan nannte Rangregel und Schwellenwert bei L = 16, 32 und 64 „unter 0,5927“. Die eigene Messung bestätigt das für L = 16 und L = 32 (−5,0 bis −12,9 Standardfehler), bei L = 64 liegt sie bei −1,2 und −1,6 Standardfehlern. Das ist Stichprobenrauschen: Eine unabhängige Neuimplementierung bei der Prüfung (4er-Zellen, L = 64, andere Zufallszahlen und andere Cluster-Bibliothek) fand mit 80 000 weiteren Läufen gepoolt −3,9 (Rangregel) und −5,0 (Schwellenwert) Standardfehler, ein Abstand von etwa −0,0003. „Unter 0,5927“ gilt damit nach der größeren Stichprobe auch bei L = 64; die Tabelle unten ist eine einzelne Stichprobe und belegt dort weder „darunter“ noch „darüber“. Bei L = 128 ist die Abweichung in der eigenen Stichprobe (3 000 Läufe) und in der Gegenprobe der Prüfung (6 000 Läufe, −1,1 und −1,8 Standardfehler) mit 0 verträglich. Die App und die Verdikt-Sätze nennen deshalb Abstände in Standardfehlern der jeweiligen Stichprobe, keine feste Aussage „darunter“.
* **Die Spannweite der Steigungen** im Fenster 10 bis 100 ist das 17,5-Fache des mittleren Fehlers (der Plan nannte „20-fach“): die Aussage „hängt von θ und L ab“ bleibt (Kriterium: mehr als das Fünffache, `tests/test_claims.py`).
* **B gegen A:** der Aufschlag bei f = 2·10⁻⁷ ist 3,5 % (Plan: 4 %), bei f = 2·10⁻⁶ 13,8 %, bei f = 2·10⁻⁵ ist das Mittel 2,6-mal so groß (Plan: 2,7-mal).
* **Ursache des Aufschlags bei f = 2·10⁻⁷ (offene Frage Z5b des Plans):** A zieht die Wachstumsversuche mit Zurücklegen; die wirksame Wachstumswahrscheinlichkeit je leerer Zelle ist deshalb kleiner als θ/N. Rechnet man A mit der Versuchszahl θ', bei der sie gleich ist, so liegt das Mittel höher (siehe Tabelle) und der Aufschlag von B schrumpft auf einen Wert innerhalb von 2 Standardfehlern. Der Unterschied zwischen A mit θ = 200 und A mit θ' = 205,0 ist 5,5 ± 2,3 (2,4 Standardfehler), der verbleibende Aufschlag von B 1,5 % (1,6 Standardfehler). Plausible Deutung: ein Teil des Aufschlags geht auf die Wachstumsregel von A zurück, nicht auf die Brandgeschwindigkeit; mit 2,4 Standardfehlern ist das nur schwach belegt, und ein Rest von rund 1,5 % ist nicht ausgeschlossen.
* **Neu gegenüber dem Plan:** Torus-Zellen nur für θ = 200 und 1000 bei L = 128 (nicht für θ = 50); Variante B nur freier Rand, L = 64 (eingefroren) und L = 32 (live).

## Modell

* **Zellen (Site):** L × L Gitter, freier Rand, Zelle besetzt mit Wahrscheinlichkeit p, 4er- oder 8er-Nachbarn. **„Spannt“:** ein Cluster berührt die oberste und die unterste Zeile. **Kanten (Bond):** jede Kante offen mit Wahrscheinlichkeit p.
* **Schwellenwert u\*:** jede Zelle (Kante) bekommt eine gleichverteilte Zahl; u\* ist der kleinste Wert, bei dem die Zellen mit Zahl ≤ u\* spannen. „Spannt bei p“ gilt genau dann, wenn u\* ≤ p; ein Lauf liefert die ganze Kurve über p. **Rangregel:** Zellen in Zufallsreihenfolge besetzen, k\* = kleinste spannende Zahl, Messwert k\*/N; E[u\*] = E[k\*]/(N + 1).
* **Waldbrand (Drossel-Schwabl), Variante A:** je Ereignis θ Wachstumsversuche an Zufallszellen mit Zurücklegen, dann ein Blitz; ein getroffener Baum brennt mit seinem 4er-Cluster im selben Ereignis ab. **Variante B:** Zeitschritte, die Front rückt eine Zelle je Schritt vor, Wachstum und Blitz laufen währenddessen weiter; **Überlappungsmaß** = f · Bäume beim Zünden · mittlere Branddauer.
* **Zähleinheiten:** Perkolation ein Lauf (ein Zufallsgitter); Waldbrand ein Brand; Standardfehler der Mittel mit Läufen bzw. Bränden als unabhängig; Fehler der Steigung aus zehn Blöcken der Brände. Einschwingzeit 20 000 Ereignisse (A) bzw. 500 Brände (B).
* Formeln und Literatur: Expander **📐 Mathematische Formulierung** der App.

## Methodik

Sechs Experimente (Rechenzeit je Klick höchstens etwa 10 s; Größeres ist eingefroren in `data/prk_tables.json`, erzeugt von `tools/prk_make_tables.py`, geprüft mit `--check`):

1. **Wann spannt ein Gitter?** Live bis L = 64, 100 bis 500 Läufe; eingefroren L = 128 und 256.
2. **Was heißt „Schwelle“?** Rangregel und Schwellenwert gegen die Literaturschwelle (eingefroren, L = 16 bis 128) und ein Gegenfall bei kleinem Gitter (live, 300 Läufe, L ≤ 40).
3. **Nachbarschaft und Duale (exakt, klein):** Aufzählung aller Mengen auf 3 × 3 und 4 × 4 Zellen, Kanten auf 3 × 2 und 3 × 3 Knoten; 4 × 3 Knoten eingefroren.
4. **Waldbrand, Potenzgesetz?** Variante A, θ ∈ {50, 200, 1000}, L ∈ {64, 128, 256}, Fenster 10 bis 100, 30 bis 300, 100 bis 1000; eingefroren 200 000 Ereignisse je Zelle; live bis L = 64 mit 15 000 Ereignissen (nach 7 500 Einschwing-Ereignissen). Die Steigung ist die einer Geraden durch die gebinnten Dichten (5 Bins je Dekade, Bins ab 5 Bränden), dazu ein zweiter Schätzer aus Zählungen; **kein Anpassungstest, kein Maximum-Likelihood-Schätzer**.
5. **Gegenfall endliche Brandgeschwindigkeit:** B gegen A bei θ = 200, L = 64 (eingefroren); live L = 32, höchstens zwei Wiederholungen.
6. **Gitterform:** Front eines Feuers im vollen Wald bei 4er- und 8er-Nachbarn, dazu der kürzeste Weg mit Kosten 1 und √2 (Dijkstra).

Zufall: SplitMix64 (Kopie der Vorlage des Portfolios, Kopier-Test), Vektorstrom gleich der Klasse; jeder Lauf bekommt einen eigenen, nicht überlappenden Zählerbereich.

## Befunde (gemessen, keine Behauptungen)

Alle Zeichenketten unten stehen wörtlich in `tests/test_claims.py::zeilen` und werden dort aus `data/prk_tables.json` bzw. live neu gebildet (`test_readme_enthaelt_jede_zahl`). Abstand = Mittel − Literaturwert, in Standardfehlern.

**Zellen, 4er, freier Rand: Mittel gegen 0,592746 (Literatur, numerisch)**

| Messung | Befund |
|---|---|
| L = 16 | L = 16: Rangregel 0,5911 ± 0,0003 (−6,1 Standardfehler), Schwellenwert 0,5887 ± 0,0003 (−12,9 Standardfehler), 40 000 Läufe |
| L = 32 | L = 32: Rangregel 0,5915 ± 0,0002 (−5,0 Standardfehler), Schwellenwert 0,5908 ± 0,0003 (−7,0 Standardfehler), 20 000 Läufe |
| L = 64 | L = 64: Rangregel 0,5926 ± 0,0002 (−1,2 Standardfehler), Schwellenwert 0,5925 ± 0,0002 (−1,6 Standardfehler), 20 000 Läufe |
| L = 128 | L = 128: Rangregel 0,5927 ± 0,0002 (−0,3 Standardfehler), Schwellenwert 0,5927 ± 0,0003 (−0,4 Standardfehler), 3 000 Läufe |

Jede Zeile ist eine einzelne Stichprobe mit einem Zufalls-Seed; bei L = 64 liegt eine größere Stichprobe tiefer (erster Punkt unter „Befunde und Korrekturen“).

**Rangregel minus Schwellenwert** (Rechnung: E[k\*]/(N (N + 1)), Test `test_schwellenwert_unter_rangregel_und_formel`)

| Messung | Befund |
|---|---|
| L = 16 | L = 16: Rangregel minus Schwellenwert 0,00238 ± 0,00015 (Rechnung 0,00230) |
| L = 32 | L = 32: Rangregel minus Schwellenwert 0,00066 ± 0,00011 (Rechnung 0,00058) |
| L = 64 | L = 64: Rangregel minus Schwellenwert 0,00007 ± 0,00005 (Rechnung 0,00014) |
| L = 128 | L = 128: Rangregel minus Schwellenwert 0,00002 ± 0,00007 (Rechnung 0,00004) |

**8er-Nachbarn: Mittel von u\* gegen 0,407254** (die Summe der beiden Schwellen ist 1)

| Messung | Befund |
|---|---|
| L = 16 | L = 16: 0,4097 ± 0,0010 (+2,5 Standardfehler, 4 000 Läufe) |
| L = 32 | L = 32: 0,4094 ± 0,0006 (+3,4 Standardfehler, 4 000 Läufe) |
| L = 64 | L = 64: 0,4073 ± 0,0004 (+0,2 Standardfehler, 4 000 Läufe) |
| L = 128 | L = 128: 0,4072 ± 0,0004 (−0,1 Standardfehler, 1 500 Läufe) |
| Summe 4er + 8er bei L = 128 (eigene Stichprobe `spann`, je 1 000 Läufe, nicht die Werte der Zeilen darüber) | 1,0008 ± 0,0006 (1,3 Standardfehler von 1) |

**Kanten: Anteil der Läufe mit u\* ≤ 1/2** (auf R × (R − 1) Knoten ist 1/2 zu erwarten, Selbstdualität; bei R × R Knoten nicht, bei 3 × 3 Knoten sind es 43/64, Aufzählung; ob es für jedes andere R × R so ist, ist nicht geprüft. Der Anteil bei 128 × 128 Knoten beruht auf nur 800 Läufen und sagt über die Richtung nichts; Test `test_selbstduale_kanten_im_rahmen_von_zwei_fehlern`)

| Messung | Befund |
|---|---|
| L = 16 | L = 16: 0,504 bei 16 × 15 Knoten, 0,527 bei 16 × 16 Knoten (4 000 Läufe je Gitter) |
| L = 32 | L = 32: 0,499 bei 32 × 31 Knoten, 0,525 bei 32 × 32 Knoten (4 000 Läufe je Gitter) |
| L = 64 | L = 64: 0,494 bei 64 × 63 Knoten, 0,516 bei 64 × 64 Knoten (4 000 Läufe je Gitter) |
| L = 128 | L = 128: 0,487 bei 128 × 127 Knoten, 0,476 bei 128 × 128 Knoten (800 Läufe je Gitter) |
| Kanten, 20 × 20 Knoten, zwei Lesarten (8 000 Läufe) | q = 0,4950 gegen q = 0,5030, Unterschied 0,0080 (Interpolation auf einem Raster mit Schritt 0,01 um 0,5, Standardfehler nicht bestimmt; die letzten Stellen sind nicht gesichert) |

**Exakt (Aufzählung aller Mengen)**

| Fall | Befund |
|---|---|
| 3 × 3 Zellen | `Zellen 3 × 3: E[k*₄] = 116/21, E[k*₈] = 94/21, Summe 10` |
| 4 × 4 Zellen | `Zellen 4 × 4: E[k*₄] = 78527/8190, E[k*₈] = 60703/8190, Summe 17` |
| Kanten 3 × 2 Knoten | Kanten 3 × 2 Knoten: 1/2 der 128 Kantenmengen |
| Kanten 3 × 3 Knoten | Kanten 3 × 3 Knoten: 43/64 der 4 096 Kantenmengen |
| Kanten 4 × 3 Knoten | Kanten 4 × 3 Knoten: 1/2 der 131 072 Kantenmengen |

**Waldbrand A (θ ∈ {50, 200, 1000}, L ∈ {64, 128, 256}, freier Rand, ein Zufalls-Seed je Zelle)**

| Messung | Befund |
|---|---|
| Steigung im Fenster 10 bis 100 | zwischen −1,18 und −1,01, Spannweite 0,166, das 17,5-Fache des mittleren Fehlers 0,0095 |
| Baumdichte beim Zünden | 0,37 bis 0,56 |
| θ = 50, L = 64 | L = 64: −1,01 im Fenster 10 bis 100, −1,98 im Fenster 100 bis 1000 |
| θ = 50, L = 128 | L = 128: −1,03 im Fenster 10 bis 100, −1,82 im Fenster 100 bis 1000 |
| θ = 50, L = 256 | L = 256: −1,07 im Fenster 10 bis 100, −1,77 im Fenster 100 bis 1000 |
| Rand, L = 128, θ = 200 | Baumdichte beim Zünden 0,408 (frei) gegen 0,397 (Torus), mittlere Brandgröße 300,4 gegen 316,6 (Standardfehler der Brandgröße 2,1 und 2,5, Brände als unabhängig; die Dichte hat keinen Standardfehler, je Zelle ein Zufalls-Seed) |

**Variante B gegen A (θ = 200, L = 64, freier Rand, Mittel der Brandgröße, Standardfehler aus den Bränden)**

| Messung | Befund |
|---|---|
| f = 2·10⁻⁷ | f = 2·10⁻⁷: Maß 0,011, Mittel 3,5 % über A (3,7 Standardfehler) |
| f = 2·10⁻⁶ | f = 2·10⁻⁶: Maß 0,12, Mittel 13,8 % über A (7,3 Standardfehler) |
| f = 2·10⁻⁵ | f = 2·10⁻⁵: Maß 1,70, Mittel 2,6-mal so groß (729 gegen 279) |
| A mit wirksamer Versuchszahl | A mit θ' = 205,0: Mittel 284,3; B bei f = 2·10⁻⁷ liegt dann 1,5 % darüber (1,6 Standardfehler) |
| θ = 1000, f = 2·10⁻⁷ | θ = 1000: Maß 0,025, Mittel 6,1 % über A |
| Live-Referenz (L = 32, sechs Wiederholungen mit je 300 Bränden) | f = 2·10⁻⁷: B/A = 1,05 ± 0,03; f = 2·10⁻⁶: B/A = 1,06 ± 0,05; f = 2·10⁻⁵: B/A = 1,32 ± 0,04 (± ist die Streuung der sechs Wiederholungen, nicht der Standardfehler; das Mittel von A ist fest angenommen; der Aufschlag hängt von L ab, bei L = 64 sind es +3,5 %, +13,8 % und das 2,6-Fache) |

**Gitterform (41 × 41)**

| Messung | Befund |
|---|---|
| Ankunftszeit / Luftlinie | 4er 1,00 bis 1,41, 8er 0,71 bis 1,00, Dijkstra höchstens 1,0824 |

**Presets** (Zufalls-Seed 5, 200 Läufe, `tests/test_claims.py::test_preset_verdikte`): Standardfall (Zellen, 4er, L = 32, p = 0,60) 126 von 200 spannen; „Unter der Schwelle“ (L = 64, p = 0,50) kein Lauf von 200; „Nahe der Schwelle“ (p = 0,59) 92; „Über der Schwelle“ (p = 0,70) 200; „8er-Nachbarn“ (L = 48, p = 0,45) 187; „Kanten“ (L = 32, p = 0,50) 109 von 200.

## Ehrliche Grenzen

* **Literaturwerte** für das unendliche Gitter: 0,592746 für 4er-Zellen ist nur numerisch bekannt (Newman, Ziff 2000, arXiv cond-mat/0005264: 0,59274621(13)); 0,407254 für 8er ist 1 minus dieser Wert (8er-Gitter als Matching-Gitter, Xun, Hao, Ziff, arXiv 2010.02895); ½ für Kanten ist der Satz von Kesten (nach Duminil-Copin, arXiv 1712.04651). Wer „Schwelle 0,5927“ sagt, meint Platz-Perkolation, 4er, unendliches Gitter.
* **Kein Potenzgesetz-Test.** Die Steigung hängt von θ, L, Fenster, Bin-Regel und Schätzer ab; für das Modell ist keine einfache Skalierung gesichert (Grassberger 2002, arXiv cond-mat/0202022; Pruessner und Jensen 2002, arXiv cond-mat/0201306). Bei θ = 50 bricht die Verteilung ab etwa Größe 100 ab (Steigung im Fenster 100 bis 1000 deutlich steiler).
* **Ein Zufalls-Seed je Waldbrand-Zelle:** die Streuung zwischen Zufalls-Seeds ist nicht gemessen; der Fehler der Steigung kommt aus zehn Blöcken eines Laufs. Der Live-Lauf hat weniger Ereignisse als die eingefrorene Messung.
* **Variante B** nur mit freiem Rand, nur L = 64 (eingefroren) und L = 32 (live), kein Torus; die Live-Anzeige ist Anschauung (zwei Wiederholungen), die belastbare Zahl ist die eingefrorene.
* **Perkolation auf dem Torus** ist nicht gemessen (nur im Waldbrand).
* Die Läufe zählen als unabhängig; die q-Werte eines Laufs sind untereinander nicht unabhängig (Raster-Experiment).
* **Nicht geprüft:** scipy-Wheels für die Python-Version der Streamlit Cloud (Rückfall: Breitensuche und Vereinigen-Suchen in reinem Python, vom Test verglichen); Rechenzeiten in der Cloud (Annahme: Faktor 3 gegen den Messrechner).
* Keine Aussage über reale Wälder oder Brände, keine Empfehlung für den Brandschutz; alle Daten und Modelle sind erfunden.

## Tests

**250 Tests**, Laufzeit der ganzen Suite auf dem Messrechner 96 Sekunden (eine Messung am 2026-12-08, unter Last; der AppTest-Teil rechnet je Lauf die ganze App).

* **Kern, Handwerte:** Handbeispiele des Plans (3 × 3 Zählungen 3, 22, 59, …; Dualität von Hand 84 − 17 = 67; Waldbrand 1 × 2 Zellen; Front 3 × 3).
* **Orakel gegen die Definition** (`tests/test_oracle_perkolation_gitter.py`): Spannen gegen Bitmasken und Union-Find, k\* gegen Zelle-für-Zelle-Besetzen, Spannwahrscheinlichkeit aller Mengen gegen die Läufe, Kanten gegen Aufzählung, Brandgröße gegen Flutfüllung, Markow-Kette 3 × 3 gegen Zufallsprobe, Front gegen Breitensuche.
* **Eigenschaften:** Spannen monoton in k; N₄(k) = C(N, k) − M₈(N − k); k\*₄ + k\*₈ = N + 1 auf 200 Reihenfolgen (8 × 8) und 4er mit 4er als Gegenprobe; Erhaltung in A und B.
* **Randfälle:** L = 1, 2; p = 0 und 1; θ = 0; leerer Wald; Blitz auf leere Zelle; Torus L = 2; Fenster ohne genug Bins (Strich statt 0); Live-Grenzen.
* **Verdikte:** Handzeilen mit Vorzeichen, Richtungswörtern und Grenzfällen (`tests/test_verdicts.py`).
* **Claims:** jede Zahl dieser README aus `data/prk_tables.json`, `--check` der Prüfzellen, Preset-Fälle live, Entscheidungskriterien K1 bis K4 (Kopf von `tools/prk_make_tables.py`).
* **Oberfläche:** AppTest (jeder Button, Regler an Minimum und Maximum, jede Option jeder Auswahl, Zweig je Schalter, Live-Knöpfe), Layout, Footer, Laufzeit-Importe.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App (sechs Experimente) |
| `prk_rng.py` | SplitMix64 (Kopie der Vorlage) |
| `prk_strom.py` | Vektorstrom gleich der Klasse, Zählerbereiche der Läufe |
| `prk_cluster.py` | Cluster, Spannprüfung, Torus-Umlauf (scipy mit Rückfall) |
| `prk_schwelle.py` | Rangregel, Schwellenwert, Spannanteil |
| `prk_bond.py` | Kanten-Perkolation |
| `prk_exakt.py` | Aufzählung kleiner Gitter, exakte Erwartungen |
| `prk_brand.py` | Waldbrand A und B |
| `prk_fit.py` | Bins, Steigung, Fehler, zweiter Schätzer, Überlappungsmaß |
| `prk_front.py` | Gitterform der Front |
| `prk_algorithm.py` | Zusammensetzung der Live-Rechnungen |
| `prk_evaluation.py` | Verdikte als reine Funktionen |
| `prk_bild.py` | Bilder der Gitter (RGB-Felder) |
| `prk_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `prk_constants.py` | Regler, feste Annahmen, Farben, Presets |
| `prk_presets.py` | Permalink, Presets, Zufalls-Seed-Button |
| `prk_layout.py` | Fester Kopf |
| `data/prk_tables.json` | eingefrorene Messtabellen |
| `tools/prk_make_tables.py` | Erzeuger der Tabellen, `--check` |
| `requirements.txt`, `requirements-dev.txt` | Laufzeit (mit scipy) bzw. plus pytest |
| `tests/` | Kern, Orakel, Claims, Verdikte, Randfälle, Oberfläche |

## Bewusst nicht umgesetzt

Maximum-Likelihood-Exponenten und Anpassungstests, Bootstrap-Fehler, gerichtete Perkolation, Perkolation auf dem Torus, Variante B mit Torus, andere Gitter als das Quadratgitter, Streuung zwischen Zufalls-Seeds im Waldbrand.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Tabellen neu erzeugen (die Log-Zeilen nennen die Sekunden je Teil) und prüfen: `python tools/prk_make_tables.py teil alle` bzw. `python tools/prk_make_tables.py --check`.

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und SciPy.

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
