import os

from arena.engines.unlimited_ocr_engine import UnlimitedOCR, _load_convert, split_pages

REPO = os.path.join(os.path.dirname(__file__), "..", "..", "Unlimited-OCR")


def test_split_pages_converts_blocks_per_page():
    convert = _load_convert(REPO)
    raw = "<PAGE><BLOCK>title<LEVEL1>[10,10,500,50]<FORK>Rechnung<BLOCK>text[10,60,500,90]<FORK>Betrag 12,50 EUR<PAGE><BLOCK>text[10,10,500,50]<FORK>Seite zwei"
    pages = split_pages(raw, 3, convert)
    assert len(pages) == 3
    assert "Rechnung" in pages[0] and "12,50" in pages[0] and "[10," not in pages[0]
    assert "Seite zwei" in pages[1] and pages[2] == ""


def test_unconfigured_is_skipped_with_reason():
    ok, why = UnlimitedOCR("unlimited_ocr", {"repo_dir": REPO}).available()
    assert not ok and "not configured" in why
