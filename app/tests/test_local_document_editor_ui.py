"""UI wiring checks for the Local Ai file editor."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "ui" / "web" / "index.html").read_text(encoding="utf-8")


def test_local_document_editor_page_and_controls_are_present():
    assert 'data-page="files"' in HTML
    assert 'id="files"' in HTML
    assert 'id="local-file-select"' in HTML
    assert 'id="local-file-content"' in HTML
    assert 'id="local-file-save"' in HTML
    assert "select_local_document" in HTML
    assert "save_local_document" in HTML
    assert "window.confirm(" in HTML


def test_desktop_visible_brand_is_local_ai():
    assert "<title>Local Ai</title>" in HTML
    assert "Local Ai · Windows" in HTML
    assert "Local Ai" in HTML
