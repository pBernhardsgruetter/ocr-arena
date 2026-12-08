# Auswertung: Formulare mit echter Handschrift

Stand 08.12.2026 · Set `corpus/forms_hw_de_*` (12 Dokumente, 24 Seiten) · GPU: RTX A4000 (16 GB), vLLM

## Ergebnis in einem Satz

LightOnOCR-3 liest echte Handschrift mit rund halb so vielen Fehlern wie PaddleOCR-VL
(Feld-CER 8–11 % statt 17 %). Font-Handschrift lesen alle drei Engines fast fehlerfrei, sie ist als
Test für Handschrift also zu einfach.

## Testset

Synthetische Schweizer Geschäftsformulare: Arbeitsrapport, Baustellenprotokoll, Schadenmeldung,
Lieferschein, Rechnung und Unternehmerformular, als Bürokopie gealtert (Schräglage, Unschärfe,
Rauschen, JPEG).

| Inhalt | Anzahl | Herkunft |
|---|---|---|
| Echte Handschrift (Notizen, Beschreibungen, Protokollzeilen, Tabellenzellen) | 138 Felder | Fotos aus [fhswf/german_handwriting](https://huggingface.co/datasets/fhswf/german_handwriting), AFL-3.0 |
| Font-Handschrift (Namen, Daten, Beträge, Telefonnummern) | 176 Felder | Handschrift-Font mit Zufallsverzerrung |
| Gedruckter Text, Tabellen, Stempel, Häkchen, Unterschriften | alle Seiten | synthetisch |

Erzeugt mit `python tools/build_synth_forms.py`; Generator in `arena/docgen/forms.py`, Lizenzhinweis in
`corpus/LICENSE-handwriting.md`.

## Engines und Einstellungen

| Engine | Bild | Prompt | Durchsatz A4000 (32 parallel, ohne Prefix-Cache) |
|---|---|---|---|
| PaddleOCR-VL 1.6 | 150 dpi | `OCR:` | 2,25 Seiten/s |
| LightOnOCR-3 0.8B | längste Seite 2048 px (Empfehlung Hersteller) | leer | 1,53 Seiten/s |
| LightOnOCR-3 1B | längste Seite 1540 px (Empfehlung Hersteller) | leer | 0,95 Seiten/s |

## Ergebnisse

### Ganze Seite

Text ohne HTML- und Markdown-Markup (LightOnOCR gibt Tabellen als HTML aus).

| Engine | CER | WER | Ausgelassen |
|---|---|---|---|
| PaddleOCR-VL 1.6 | 9,9 % | 22,9 % | 2,1 % |
| LightOnOCR-3 0.8B | **5,7 %** | **14,4 %** | **0,7 %** |
| LightOnOCR-3 1B | 8,6 % | 18,2 % | 0,8 % |

### Handschriftliche Felder

Pro Feld wird die passendste Stelle der Ausgabe gesucht und Zeichen für Zeichen verglichen.
Aufzählungszeichen am Anfang, Satzzeichen am Ende, Gross-/Kleinschreibung und Leerzeichen zählen nicht.

| Engine | Echt: Feld-CER | Echt: ≤ 1 Zeichen falsch | Echt: exakt | Font: Feld-CER | Font: ≤ 1 Zeichen falsch |
|---|---|---|---|---|---|
| PaddleOCR-VL 1.6 | 17,4 % | 36/138 | 26/138 | 4,8 % | 163/176 |
| LightOnOCR-3 0.8B | 10,6 % | 64/138 | 51/138 | **1,5 %** | **172/176** |
| LightOnOCR-3 1B | **8,6 %** | **69/138** | **56/138** | **1,5 %** | 170/176 |

### Typische Fehler bei echter Handschrift

| Wahrheit | LightOnOCR-3 1B | PaddleOCR-VL 1.6 |
|---|---|---|
| Vergleichsausdrücke | Vergadrosausdrücke | 4 Vergäckswäsche 1. |
| Geoinformatik analysiert räumliche Daten. | Geeinformatik analysiert säumliche Daten. | Geoinformelt analysiert iumumlike Daten |
| Softwaretest garantiert Qualität. | Softwredest garantiert Qualität. | Softwarest garundet Qualität. |
| Aufgaben des Aufsichtsrat | Aufgaben des Aufsichtsrat | Auftagen des Aufsichtssat |
| Anwendungsbereiche | Anwendungsberichte | Anwendungsbereiche |

## Einordnung

- **Font-Handschrift überschätzt die Modelle.** Mit Font-Handschrift liegen alle drei Engines bei 1–5 %
  Feld-CER. Für die Wahl der Handschrift-Strategie zählt nur das Ergebnis mit echter Handschrift.
- **LightOnOCR-3 ist für Pass 1 die bessere Wahl als PaddleOCR-VL.** Es macht halb so viele Fehler und lässt
  fast nichts aus. Das 0.8B ist auf der ganzen Seite am besten und bei echter Handschrift knapp hinter dem
  1B, bei 60 % mehr Durchsatz.
- **Gleiches Bild wie auf dem Kundendokument** (13 Seiten, 66 handschriftliche Felder, exakte Felder):
  PaddleOCR-VL 23/66, LightOnOCR-3 1B 47/66, LightOnOCR-3 0.8B 47/66, Gemini 4 Hydrogen 51/66.
- **Gefährlich sind plausible Verleser** wie «Anwendungsberichte» statt «Anwendungsbereiche»: ein echtes Wort,
  das keine Rechtschreibprüfung findet. Abfangen lassen sie sich nur durch den Abgleich zweier Lesungen
  (Pass 1 gegen Pass 2) oder durch Plausibilitätsregeln bei Zahlen.

## Einschränkungen

- 24 Seiten sind eine kleine Stichprobe; Unterschiede von 1–2 Prozentpunkten sind nicht belastbar.
- Die Wahrheit der echten Handschrift sind die Transkriptionen des Datensatzes; sie können selbst Fehler
  enthalten.
- Die Handschrift stammt aus Vorlesungs- und Schulnotizen, nicht aus ausgefüllten Formularen; Inhalt
  und Schreibsituation weichen von Kundendokumenten ab.
- Gemini 4 Hydrogen und andere API-Modelle sind auf diesem Set nicht gemessen.
- Die Bildauflösung unterscheidet sich je Engine (jeweils die Empfehlung des Herstellers).

## Reproduzieren

```bash
python tools/build_synth_forms.py                     # Set erzeugen (lädt ~1.1 GB in .cache/hw)
# vLLM-Server starten, z. B. LightOnOCR-3 0.8B auf Port 8083, dann:
python tools/ocr_forms.py 8083 LightOnOCR-3-0.8B lightonocr_3_08b 2048px ""
python tools/ocr_forms.py 8080 PaddleOCR-VL-1.6 paddleocr_vl_16 150dpi "OCR:"
python tools/score_forms.py paddleocr_vl_16 lightonocr_3_08b lightonocr_3_1b
```
