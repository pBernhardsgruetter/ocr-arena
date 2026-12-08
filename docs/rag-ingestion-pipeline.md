# Agentic RAG – Ingestion-Pipeline (Zielbild)

Ziel: rund 5 TB gescannte Kundendokumente (viele mehrseitig, mit Handschrift) zu Markdown im Blob Storage
umwandeln und in Weaviate durchsuchbar machen. Genau, schnell und zu tragbaren Kosten.
Diagramm: [`rag-ingestion-pipeline.mmd`](rag-ingestion-pipeline.mmd), gerendert als
[`rag-ingestion-pipeline.png`](rag-ingestion-pipeline.png).

## Grundprinzip

**Günstig für alle Seiten, teuer nur wo nötig, und das Teure erst, wenn es gebraucht wird.**

| Stufe | Was | Warum (Befund aus den Tests) |
|---|---|---|
| Triage | Duplikate per Hash entfernen, PDFs mit Textlayer direkt extrahieren | Jede Seite, die hier wegfällt, kostet kein OCR. |
| Pass 1 | PaddleOCR-VL lokal auf allen Scan-Seiten | Gedruckter Text sehr gut (0.4–2 % CER), 1.4 s/Seite. Lässt Handschrift aber stillschweigend weg (23/66 Felder). |
| Router | Eskaliert Seiten mit Handschrift, wenig Text bei viel Tinte, Formularen | Paddle liefert bei Handschrift Lücken statt Fehlern, deshalb ist «zu wenig Text» ein gutes Signal. |
| Pass 2 | Gemini 4 Hydrogen über die Batch-API, nur Handschrift-Ausschnitte, Seite für Seite, wörtlich | Beste Handschrift-Erkennung (51/66 Felder, 9.5 % CER roh). Mit Markdown-Anweisung in einem Schritt jedoch 23.7 % CER: das Modell interpretiert, verschiebt Werte und legt Seiten zusammen. |
| Validierung | Pass 1 ↔ Pass 2 abgleichen; Wiederholungen im gedruckten Text; Summen, MwSt, Prüfziffern | Gemini erfindet plausible Werte, z. B. einen realistisch klingenden, aber falschen Personennamen statt des handschriftlichen. Zwei Läufe unterscheiden sich fast nur bei unsicheren Feldern, eine Abweichung ist deshalb ein zuverlässiges Flag. |
| Strukturieren | Abschrift → Markdown mit Tabellen, durch ein günstiges Text-LLM | Lesen und Strukturieren getrennt halten, dann verschiebt das Modell keine Werte zwischen Feldern. |
| Index | Weaviate hybrid: BM25 + Text-Vektor; Bild-Vektor optional | BM25 auf günstigem OCR-Text fand die richtige Seite am besten (R@3 0.87–0.93). Bild-Embeddings (Qwen3-VL R@1 0.57, Mistral @1036 px 0.50) sind ein Zusatzkanal, kein Ersatz. |
| Lesen bei Bedarf | Bei Treffern mit Flag liest das VLM das Seitenbild zweimal, vergleicht und speichert das Ergebnis | Die meisten Seiten werden nie abgefragt. Bezahlt wird nur, was jemand tatsächlich braucht. |
| OCR-Arena | 100–200 Kundenseiten mit korrigierter Wahrheit | Legt Schwellwerte, Modell und Prompt fest. Die bisherigen Zahlen beruhen auf **einem** Dokument. |

## Prompt für Pass 2 (Ausgangspunkt)

- Eine Seite pro Aufruf, wörtliche Abschrift in Lesereihenfolge.
- Nichts korrigieren, ergänzen oder kommentieren; leere Felder bleiben leer, Striche bleiben Striche.
- Unleserliches als `[?]` markieren statt raten.
- Werte direkt hinter ihrem Formularlabel ausgeben.

## Offene Punkte

1. Inventar der 5 TB: Seitenzahl, Anteil Textlayer, Duplikate, Anteil Handschrift. Davon hängen die Kosten ab.
2. Test-Datensatz aus Kundendaten aufbauen und die Wahrheitsdaten korrigieren (die Wahrheitsdatei des realen Testdokuments enthält Fehler, z. B. auf Seite 6).
3. Gemini 4 Hydrogen über die API messen: Kosten pro Seite, Durchsatz, Wirkung des strengen Prompts.
4. Datenschutz klären: Dürfen Kundendokumente an Google gesendet werden? Falls nicht: bestes lokales Modell (bisher Granite-Docling 2B) für Pass 2.
5. Bild-Vektor nur einführen, wenn ein Test auf echten Kundendaten einen Mehrwert zeigt (Pläne, Fotos, reine Handschrift).
