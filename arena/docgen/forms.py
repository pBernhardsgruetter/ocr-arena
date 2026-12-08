"""Synthetic Swiss business forms with REAL handwriting.

Free-text fields (notes, descriptions, minutes) use line images of real German handwriting from
the fhswf/german_handwriting dataset (AFL-3.0, see corpus/LICENSE-handwriting.md). The ink is
cut out of the photo (background estimate + connected components, so neighbouring lines and the
photo edge are dropped) and pasted into the form. Short structured fields (names, dates,
amounts, phone numbers) use the font-based handwriting of render.Page, because no real
handwriting with those exact values exists. Each handwritten region in the truth carries
"source": "real" or "font", so the two can be scored separately.

Truth regions in a table carry "in_table": True and are left out of the page text (the table
region already holds that text), so the page text has no duplicates."""
import io
import json
import math
import random
import re
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont, ImageFilter

from . import content as C
from .render import Page, degrade, to_jpeg, find_font, PRINTED, HAND

INKS = [(28, 38, 135), (22, 22, 28), (20, 60, 150)]


class HandwritingBank:
    """Cleaned real handwriting lines: list of (alpha float32 HxW in 0..1, text)."""

    def __init__(self, parquets, rng: random.Random, max_lines=900):
        import pyarrow.parquet as pq
        rows = []
        for f in parquets:
            t = pq.read_table(f)
            rows += list(zip(t.column("image").to_pylist(), t.column("text").to_pylist()))
        rng.shuffle(rows)
        self.lines = []
        for im, text in rows:
            text = re.sub(r"\s+", " ", text or "").strip()
            if not (6 <= len(text) <= 75):
                continue
            a = clean_line(Image.open(io.BytesIO(im["bytes"])))
            # width must fit the text length, else parts of the line were lost (or debris kept)
            if a is not None and 0.28 * len(text) <= a.shape[1] / a.shape[0] <= 0.9 * len(text):
                self.lines.append((a, text))
            if len(self.lines) >= max_lines:
                break
        self.used = set()

    def take(self, max_w, line_h, rng):
        """A not yet used line that fits max_w when its crop is scaled to ~1.3*line_h."""
        target = int(line_h * 1.3)
        cands = [i for i, (a, _) in enumerate(self.lines)
                 if i not in self.used and a.shape[1] * target / a.shape[0] <= max_w
                 and a.shape[1] * target / a.shape[0] >= max_w * 0.35]
        if not cands:
            return None
        i = rng.choice(cands)
        self.used.add(i)
        a, text = self.lines[i]
        w = int(a.shape[1] * target / a.shape[0])
        return cv2.resize(a, (w, target), interpolation=cv2.INTER_AREA), text


def clean_line(img: Image.Image, H=160):
    """Ink alpha of one photographed handwriting line, or None if it can't be cut out cleanly."""
    g = np.array(img.convert("L"))
    s = H / g.shape[0]
    g = cv2.resize(g, (max(1, int(g.shape[1] * s)), H), interpolation=cv2.INTER_AREA)
    # paper estimate: closing removes dark strokes narrower than the kernel (a median would sink
    # into dense felt-pen writing and punch holes into thick strokes)
    bg = cv2.GaussianBlur(cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))), (0, 0), 6)
    diff = np.clip(bg.astype(np.float32) - g.astype(np.float32), 0, 255)
    binary = (diff > 16).astype(np.uint8)
    # ruled / grid paper: long straight structures are not ink of the line
    rules = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (int(H * 0.9), 1)))
    rules |= cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(H * 0.8))))
    if rules.any():  # erase the grid by inpainting, so strokes crossing it stay connected
        rules = cv2.dilate(rules, np.ones((3, 3), np.uint8))
        diff = cv2.inpaint(diff.astype(np.uint8), rules, 4, cv2.INPAINT_TELEA).astype(np.float32)
        binary = (diff > 16).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(binary, 8)
    W = g.shape[1]
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < 6:
            continue
        cy = cen[i][1]
        if (y <= 1 or y + h >= H - 1) and not (0.28 * H < cy < 0.72 * H):
            continue  # fragment of the line above/below
        if (x <= 1 or x + w >= W - 1) and h > 0.6 * H:
            continue  # photo edge
        keep[i] = True
    m = keep[lab]
    if m.sum() < 150:
        return None
    # opacity relative to this line's stroke contrast: faint pencil and bold felt pen both end
    # up as crisp strokes instead of a halo of background noise
    p95 = float(np.percentile(diff[m], 95))
    if p95 < 25:
        return None
    m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    alpha = np.clip((diff - 0.38 * p95) / (0.45 * p95), 0, 1) * m
    ys, xs = np.nonzero(alpha > 0.15)
    y0, y1, x0, x1 = max(ys.min() - 3, 0), ys.max() + 4, max(xs.min() - 3, 0), xs.max() + 4
    a = alpha[y0:y1, x0:x1].astype(np.float32)
    if a.shape[1] < 60 or a.shape[0] < 40 or a.shape[1] / a.shape[0] > 22:
        return None
    # quality: ink must cover most columns and no long gaps (lost words)
    cols = (a > 0.3).any(axis=0)
    if cols.mean() < 0.5:
        return None
    gaps, run = [], 0
    for c in cols:
        run = 0 if c else run + 1
        gaps.append(run)
    if max(gaps) > 0.9 * a.shape[0]:
        return None
    return a


class FormPage(Page):
    def __init__(self, rng, bank: HandwritingBank, ink):
        super().__init__(rng)
        self.bank, self.ink = bank, ink
        self.hfont = ImageFont.truetype(self.hf, 52)

    # --- primitives -------------------------------------------------------------------------
    def text(self, x, y, s, px=30, bold=False, kind="printed", record=True, fill="black"):
        self.d.text((x, y), s, font=self.font(px, bold), fill=fill)
        if record:
            self.truth.append({"kind": kind, "text": s})
        return self.d.textlength(s, font=self.font(px, bold))

    def real_hw(self, x, y, max_w, line_h=54, in_table=False):
        got = self.bank.take(max_w, line_h, self.r)
        if got is None:
            return None
        a, text = got
        a = a[:, :, None] * self.r.uniform(0.8, 1.0)
        H, W = a.shape[:2]
        y = int(y - H * 0.55)
        x0, y0 = max(x, 0), max(y, 0)
        a = a[y0 - y:, x0 - x:][: self.h - y0, : self.w - x0]
        region = np.array(self.img, np.float32)[y0:y0 + a.shape[0], x0:x0 + a.shape[1]]
        region = region * (1 - a) + np.array(self.ink, np.float32) * a
        self.img.paste(Image.fromarray(region.astype("uint8")), (x0, y0))
        self.d = ImageDraw.Draw(self.img)
        self.truth.append({"kind": "handwritten", "text": text, "source": "real", **({"in_table": True} if in_table else {})})
        return text

    def font_hw(self, x, y, value, px=46, in_table=False):
        """Font-based handwriting (same jitter as Page.handwritten), baseline-ish at y."""
        hf = ImageFont.truetype(self.hf, px)
        layer = Image.new("L", (self.w, int(px * 2.4)), 0)
        ld = ImageDraw.Draw(layer)
        cx = x
        for ch in value:
            adv = ld.textlength(ch, font=hf)
            if ch != " ":
                gl = Image.new("L", (px * 2, px * 2), 0)
                ImageDraw.Draw(gl).text((int(px * 0.4), int(px * 0.3)), ch, font=hf, fill=255)
                gl = gl.rotate(self.r.uniform(-8, 8), resample=Image.BICUBIC)
                sc = self.r.uniform(0.9, 1.1)
                gl = gl.resize((int(gl.width * sc), int(gl.height * sc)))
                layer.paste(255, (int(cx - px * 0.4), int(self.r.uniform(-3, 5))), gl)
            cx += adv * self.r.uniform(1.0, 1.1)
        layer = layer.filter(ImageFilter.GaussianBlur(0.8))
        self.img.paste(Image.new("RGB", layer.size, self.ink), (0, int(y - px * 1.05)), layer)
        self.d = ImageDraw.Draw(self.img)
        self.truth.append({"kind": "handwritten", "text": value, "source": "font", **({"in_table": True} if in_table else {})})

    def hline(self, x0, x1, y, grey=150, w=2):
        self.d.line([(x0, y), (x1, y)], fill=(grey, grey, grey), width=w)

    def checkbox(self, x, y, label, checked):
        s = 30
        self.d.rectangle([x, y, x + s, y + s], outline="black", width=2)
        if checked:  # hand-drawn cross
            j = lambda: self.r.uniform(-4, 4)
            for (ax, ay, bx, by) in ((x - 4, y - 2, x + s + 6, y + s + 2), (x + s + 4, y - 4, x - 2, y + s + 4)):
                self.d.line([(ax + j(), ay + j()), (bx + j(), by + j())], fill=self.ink, width=4)
        self.d.text((x + s + 14, y - 2), label, font=self.font(28), fill="black")
        self.truth.append({"kind": "printed", "text": label})
        self.truth.append({"kind": "checkbox", "text": "", "label": label, "checked": checked})

    def signature(self, x, y, w=300):
        pts, cx = [], x
        for _ in range(self.r.randint(5, 9)):
            cx += self.r.uniform(15, w / 6)
            pts.append((cx, y + self.r.uniform(-35, 20)))
        for k in range(len(pts) - 1):
            (ax, ay), (bx, by) = pts[k], pts[k + 1]
            mx, my = (ax + bx) / 2, min(ay, by) - self.r.uniform(10, 40)
            curve = [((1 - t) ** 2 * ax + 2 * (1 - t) * t * mx + t * t * bx, (1 - t) ** 2 * ay + 2 * (1 - t) * t * my + t * t * by)
                     for t in np.linspace(0, 1, 14)]
            self.d.line(curve, fill=self.ink, width=3)
        self.truth.append({"kind": "image", "text": ""})  # a signature must yield no text

    def stamp(self, x, y, lines, colour=(200, 40, 40)):
        f = self.font(30, True)
        w = int(max(self.d.textlength(s, font=f) for s in lines)) + 40
        h = 46 * len(lines) + 24
        layer = Image.new("RGBA", (w + 8, h + 8), (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        ld.rectangle([4, 4, w, h], outline=colour + (210,), width=4)
        for i, s in enumerate(lines):
            ld.text((22, 16 + 46 * i), s, font=f, fill=colour + (200,))
        layer = layer.rotate(self.r.uniform(-7, 7), expand=True, resample=Image.BICUBIC)
        self.img.paste(layer, (x, y), layer)
        self.d = ImageDraw.Draw(self.img)
        self.truth.append({"kind": "printed", "text": " ".join(lines), "stamp": True})

    def ruled_box(self, title, n_lines, gap=74):
        self.text(self.m, self.y, title, 30, True)
        self.y += 50
        top = self.y
        written = 0
        for i in range(n_lines):
            yy = self.y + gap * (i + 1)
            self.hline(self.m, self.w - self.m, yy, 185)
            if i < n_lines - self.r.randint(0, 1):
                if self.real_hw(self.m + self.r.randint(8, 40), yy - 18, self.w - 2 * self.m - 60):
                    written += 1
        self.d.rectangle([self.m - 10, top - 6, self.w - self.m + 10, self.y + gap * n_lines + 20], outline=(90, 90, 90), width=2)
        self.y += gap * n_lines + 50

    def letterhead(self, r):
        firm = r.choice(["Bühler Haustechnik AG", "Küng Bau GmbH", "Gräub Elektro AG", "Zürcher Gartenbau",
                         "Hässig Sanitär AG", "Weber Malerei GmbH", "Fröhlich Storenbau AG"])
        self.text(self.m, self.y, firm, 40, True)
        addr = C.address(r)
        self.text(self.m, self.y + 56, addr, 24, fill=(70, 70, 70))
        phone = f"Tel. 0{r.randint(31, 81)} {r.randint(100, 999)} {r.randint(10, 99)} {r.randint(10, 99)}"
        self.text(self.w - self.m - 330, self.y + 56, phone, 24, fill=(70, 70, 70))
        self.hline(self.m, self.w - self.m, self.y + 100, 60, 3)
        self.y += 140
        return firm

    def field_row(self, label, value, x=None, w=None, real=False):
        x = self.m if x is None else x
        lw = self.text(x, self.y, label, 28)
        vx = int(x + lw + 24)
        end = (self.w - self.m) if w is None else x + w
        self.hline(vx - 6, end, self.y + 40, 160)
        if real:
            self.real_hw(vx + 10, self.y + 22, end - vx - 20)
        else:
            self.font_hw(vx + 10, self.y + 34, value)

    def grid(self, head, rows, widths, hand_cols=(), real_cols=(), rh=78):
        """Table with printed header; hand_cols get font handwriting, real_cols real lines."""
        W = self.w - 2 * self.m
        xs = [self.m]
        for fr in widths:
            xs.append(xs[-1] + int(W * fr))
        y0 = self.y
        fb = self.font(26, True)
        for ci, h in enumerate(head):
            self.d.text((xs[ci] + 10, y0 + 18), h, font=fb, fill="black")
        cells = [list(head)]
        for ri, row in enumerate(rows):
            yy = y0 + rh * (ri + 1)
            out = []
            for ci, val in enumerate(row):
                if ci in real_cols:
                    t = self.real_hw(xs[ci] + 8, yy + rh // 2 + 6, xs[ci + 1] - xs[ci] - 16, line_h=42, in_table=True)
                    out.append(t or "")
                elif ci in hand_cols and val:
                    self.font_hw(xs[ci] + 12, yy + rh - 16, val, px=40, in_table=True)
                    out.append(val)
                else:
                    if val:
                        self.d.text((xs[ci] + 10, yy + 18), val, font=self.font(26), fill="black")
                    out.append(val)
            cells.append(out)
        n = len(rows) + 1
        for i in range(n + 1):
            self.d.line([(xs[0], y0 + i * rh), (xs[-1], y0 + i * rh)], fill="black", width=2)
        for x in xs:
            self.d.line([(x, y0), (x, y0 + n * rh)], fill="black", width=2)
        self.truth.append({"kind": "table", "rows": cells, "text": "\n".join(" ".join(c for c in r if c) for r in cells)})
        self.y = y0 + n * rh + 40


# --- page templates ---------------------------------------------------------------------------
def t_rapport(p: FormPage, r):
    p.letterhead(r)
    p.text(p.m, p.y, f"Arbeitsrapport Nr. {r.randint(1000, 9999)}", 44, True); p.y += 80
    p.field_row("Kunde:", C.person(r)); p.y += 70
    p.field_row("Objekt:", C.address(r)); p.y += 70
    p.field_row("Auftrag:", "", real=True); p.y += 90
    rows = [[C.date(r)[:5] + ".", C.person(r).split()[0], f"{r.randint(1, 9)},{r.choice(['0', '5'])}", ""] for _ in range(r.randint(4, 6))]
    p.grid(["Datum", "Mitarbeiter", "Std.", "Ausgeführte Arbeiten"], rows, [0.14, 0.2, 0.1, 0.56], hand_cols=(0, 1, 2), real_cols=(3,))
    p.ruled_box("Bemerkungen", 4)
    p.text(p.m, p.y, "Visum Kunde:", 26); p.signature(p.m + 200, p.y + 20)
    p.text(p.w // 2 + 40, p.y, "Visum Monteur:", 26); p.signature(p.w // 2 + 260, p.y + 20)


def t_protokoll(p: FormPage, r):
    p.letterhead(r)
    p.text(p.m, p.y, "Protokoll Baustellenbegehung", 44, True); p.y += 80
    p.text(p.m, p.y, f"Projekt: Sanierung {r.choice(C.DE_STREETS)} {r.randint(1, 80)}, {r.choice(C.DE_PLACES)}", 28); p.y += 46
    p.text(p.m, p.y, f"Datum: {C.date(r)}   Teilnehmer: {C.person(r)}, {C.person(r)}, {C.person(r)}", 28); p.y += 70
    for k in range(1, 3):
        p.ruled_box(f"Traktandum {k}: " + r.choice(["Stand der Arbeiten", "Mängel", "Termine", "Kosten", "Sicherheit"]), 4, gap=72)
    rows = [[C.person(r).split()[1], "", C.date(r)] for _ in range(3)]
    p.text(p.m, p.y, "Pendenzen", 30, True); p.y += 50
    p.grid(["Wer", "Was", "Bis"], rows, [0.18, 0.62, 0.2], hand_cols=(0, 2), real_cols=(1,))
    p.ruled_box("Nächste Begehung / Notizen", 3)


def t_schaden(p: FormPage, r):
    p.letterhead(r)
    p.text(p.m, p.y, "Schadenmeldung", 44, True); p.y += 80
    p.field_row("Name:", C.person(r)); p.y += 70
    p.field_row("Adresse:", C.address(r)); p.y += 70
    p.field_row("Schadendatum:", C.date(r), w=700)
    p.y += 80
    p.text(p.m, p.y, "Art des Schadens:", 28, True); p.y += 50
    opts = ["Wasser", "Feuer", "Glasbruch", "Diebstahl", "Elementar"]
    pick = r.randrange(len(opts))
    for i, o in enumerate(opts):
        p.checkbox(p.m + (i % 3) * 420, p.y + (i // 3) * 54, o, i == pick)
    p.y += 130
    p.ruled_box("Schilderung des Hergangs", 5)
    p.field_row("Geschätzter Schaden in CHF:", C.amount(r).replace(" CHF", ""), w=900); p.y += 90
    p.text(p.m, p.y, "Unterschrift:", 26); p.signature(p.m + 200, p.y + 20)
    p.stamp(p.w - p.m - 420, p.y - 40, ["EINGEGANGEN", C.date(r)])


def t_lieferschein(p: FormPage, r):
    p.letterhead(r)
    p.text(p.m, p.y, f"Lieferschein {C.refno(r).replace('RE', 'LS')}", 44, True); p.y += 80
    p.text(p.m, p.y, f"Empfänger: {C.person(r)}, {C.address(r)}", 28); p.y += 70
    rows = [[str(i + 1), r.choice(C.DE_ITEMS), str(r.randint(1, 40)), ""] for i in range(r.randint(4, 7))]
    for row in rows:
        row[3] = row[2] if r.random() < 0.7 else str(max(0, int(row[2]) - r.randint(1, 3)))
    p.grid(["Pos", "Artikel", "Bestellt", "Geliefert"], rows, [0.08, 0.52, 0.18, 0.22], hand_cols=(3,))
    p.ruled_box("Bemerkung Empfänger", 3)
    p.field_row("Datum:", C.date(r), w=600); p.y += 90
    p.text(p.m, p.y, "Ware erhalten:", 26); p.signature(p.m + 220, p.y + 20)
    p.stamp(p.w - p.m - 380, p.y - 60, ["GEPRÜFT", C.date(r)], colour=(40, 70, 170))


def t_rechnung(p: FormPage, r):
    p.letterhead(r)
    p.text(p.m, p.y, f"Rechnung {C.refno(r)}", 44, True); p.y += 80
    p.text(p.m, p.y, f"{C.person(r)}, {C.address(r)}", 28); p.y += 70
    rows = C.table(r, "de", r.randint(4, 6))
    p.grid(rows[0], rows[1:], [0.08, 0.5, 0.14, 0.28])
    p.text(p.m, p.y, f"Zahlbar innert 30 Tagen auf {C.iban(r)}", 26); p.y += 90
    p.real_hw(p.m + 40, p.y, 900); p.y += 80   # margin note
    p.real_hw(p.m + 40, p.y, 900); p.y += 100
    p.field_row("Visum:", r.choice(["HM", "AS", "TK", "UB"]), w=420)
    p.stamp(p.w - p.m - 400, p.y - 150, ["BEZAHLT", C.date(r)])


def t_unternehmer(p: FormPage, r):
    p.letterhead(r)
    p.text(p.m, p.y, "Unternehmerformular", 44, True); p.y += 70
    p.text(p.m, p.y, "(bitte vollständig ausfüllen)", 26); p.y += 60
    p.checkbox(p.m, p.y, "Alleinunternehmung", True); p.checkbox(p.m + 520, p.y, "Arbeitsgemeinschaft (ARGE)", False); p.y += 70
    vals = [("Firmenname:", r.choice(["Sonnenschutz", "Holzbau", "Metallbau", "Plattenbeläge"]) + " " + r.choice(C.DE_LAST) + " AG"),
            ("Geschäftsdomizil:", f"{r.randint(1000, 9999)} {r.choice(C.DE_PLACES)}"),
            ("Telefon:", f"+41 {r.randint(31, 81)} {r.randint(100, 999)} {r.randint(10, 99)} {r.randint(10, 99)}"),
            ("Sachbearbeiter:", C.person(r)), ("Gründungsjahr:", str(r.randint(1950, 2020))),
            ("Belegschaft:", f"{r.randint(3, 80)} Personen"), ("davon Lehrlinge:", str(r.randint(0, 6)))]
    p.grid(["Angabe", "Eintrag"], [[a, b] for a, b in vals], [0.36, 0.64], hand_cols=(1,))
    p.ruled_box("Referenzobjekte (Objekt, Bauherr, Jahr)", 3)
    p.text(p.m, p.y, "Ort, Datum:", 26); p.font_hw(p.m + 180, p.y + 34, f"{r.choice(C.DE_PLACES)}, {C.date(r)}")
    p.signature(p.w // 2 + 200, p.y + 20)


TEMPLATES = [t_rapport, t_protokoll, t_schaden, t_lieferschein, t_rechnung, t_unternehmer]


def build_forms(out_dir: Path, parquets, n_docs=12, seed=7, level="scan", dpi=200, q=80):
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    bank = HandwritingBank(parquets, random.Random(seed + 1))
    made = []
    for i in range(n_docs):
        doc_id = f"forms_hw_de_{i:02d}"
        r = random.Random(f"{seed}/{doc_id}")
        ink = INKS[i % len(INKS)]
        pdf = pymupdf.open()
        pages = []
        for n, tpl in enumerate((TEMPLATES[i % 6], TEMPLATES[(i + 3) % 6])):
            p = FormPage(r, bank, ink)
            tpl(p, r)
            img = degrade(p.img, r, level)
            page = pdf.new_page(width=595.28, height=841.89)
            page.insert_image(page.rect, stream=to_jpeg(img, dpi, q))
            text = "\n".join(x["text"] for x in p.truth if x["text"] and not x.get("in_table"))
            pages.append({"page": n + 1, "text": text, "regions": p.truth, "blank": False, "template": tpl.__name__[2:]})
        pdf.save(out_dir / f"{doc_id}.pdf", deflate=True)
        meta = {"id": doc_id, "profile": "forms_hw", "lang": "de", "n_pages": len(pages), "dpi": dpi, "degradation": level,
                "pages": pages, "fonts": {"printed": Path(find_font(PRINTED)).name, "handwriting": Path(find_font(HAND)).name},
                "handwriting_source": "fhswf/german_handwriting (AFL-3.0) for source=real regions", "synthetic": True}
        (out_dir / f"{doc_id}.truth.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        made.append(meta)
    return made
