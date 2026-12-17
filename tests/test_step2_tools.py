"""Step 2 tests: Playwright ComputerBrowserSession lifecycle, hybrid (x, y) click, and multimodal screenshot blocks."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

from langchain_core.messages import ToolMessage
from langchain_google_genai.chat_models import _convert_tool_message_to_parts

from deepagent_harness.agent.s2_environment import ComputerBrowserSession
from deepagent_harness.agent.s3_tools import create_browser_tools, create_research_tools


def test_research_tools_registered() -> None:
    tools = {t.name: t for t in create_research_tools()}
    assert set(tools.keys()) == {"web_search", "read_webpage_markdown"}


def test_browser_session_hybrid_dom_click_screenshot_and_teardown(tmp_path: Path) -> None:
    html_doc = """
    <!doctype html>
    <html>
      <head><title>Harness Test Page</title></head>
      <body style="margin: 40px; font-family: sans-serif;">
        <h1 id="status">Initial State</h1>
        <button
          id="magic-btn"
          style="width: 180px; height: 60px; font-size: 18px;"
          onclick="document.getElementById('status').innerText = 'Clicked via XY!';"
        >
          Activate Harness
        </button>
      </body>
    </html>
    """
    data_url = f"data:text/html,{quote(html_doc)}"

    with ComputerBrowserSession(headless=True, artifacts_dir=tmp_path) as session:
        assert session.is_open is True
        tools = {t.name: t for t in create_browser_tools(session)}
        assert "browser_screenshot" in tools
        assert "browser_click_at" in tools
        assert "browser_submit_or_confirm" in tools

        # 1. Navigate & read fast DOM text
        nav_out = tools["browser_navigate"].invoke({"url": data_url})
        assert "Harness Test Page" in nav_out

        text_before = tools["browser_get_page_text"].invoke({})
        assert "Initial State" in text_before

        # 2. List interactive elements & get exact (x, y) center coordinates
        elements = session.list_interactive_elements()
        assert len(elements) == 1
        btn = elements[0]
        assert btn.tag == "button"
        assert "Activate Harness" in btn.label
        assert 0 < btn.x < 1280
        assert 0 < btn.y < 800

        # 3. Visual Computer-Use: click at exact (x, y) pixel coordinates!
        click_out = tools["browser_click_at"].invoke({"x": btn.x, "y": btn.y})
        assert "Activate Harness" in click_out

        text_after = tools["browser_get_page_text"].invoke({})
        assert "Clicked via XY!" in text_after

        # 4. Multimodal screenshot saved to /artifacts/ + Gemini Part conversion check
        shot_blocks = tools["browser_screenshot"].invoke({"save_as": "proof.png"})
        assert isinstance(shot_blocks, list)
        assert len(shot_blocks) == 2
        assert shot_blocks[0]["type"] == "text"
        assert shot_blocks[1]["type"] == "image_url"

        saved_png = tmp_path / "proof.png"
        assert saved_png.exists()
        assert saved_png.stat().st_size > 1000
        # Verify PNG magic header bytes
        assert saved_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        # Verify langchain-google-genai converts this multimodal ToolMessage into Image + FunctionResponse Parts!
        tool_msg = ToolMessage(
            content=shot_blocks,
            name="browser_screenshot",
            tool_call_id="call_shot_1",
        )
        gemini_parts = _convert_tool_message_to_parts(
            tool_msg,
            name="browser_screenshot",
            model="gemini-3.5-flash-lite",
        )
        assert len(gemini_parts) == 2
        assert gemini_parts[0].inline_data is not None
        assert gemini_parts[0].inline_data.mime_type == "image/png"
        assert gemini_parts[1].function_response is not None

    # 5. Guaranteed teardown on context exit!
    assert session.is_open is False
