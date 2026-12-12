"""Regression checks for contextual tool discovery and the thinking indicator UI."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "ui" / "web" / "index.html").read_text(encoding="utf-8")


def test_advanced_tools_are_not_pinned_in_persistent_navigation():
    for page in ("github", "attach", "cloud", "workspace"):
        assert f'class="side-action" data-page="{page}"' not in HTML
        assert f'class="rail-btn" title=' not in HTML or f'data-page="{page}"' not in HTML


def test_contextual_tool_discovery_keeps_feature_pages_and_maps_intents():
    for page in ("github", "attach", "cloud", "workspace"):
        assert f'id="{page}"' in HTML
        assert f"page:'{page}'" in HTML
    assert "suggestContextualTool(lastUserPrompt)" in HTML
    assert "lastUserPrompt=value" in HTML
    assert "context-tool-open" in HTML


def test_thinking_indicator_uses_theme_tokens_and_respects_reduced_motion():
    assert "#composer-state.is-thinking::before" in HTML
    assert "background-color:var(--muted)" in HTML
    assert "prefers-reduced-motion:reduce" in HTML
    assert "is-long-thinking" in HTML
    assert "thinkingLongTimer" in HTML
