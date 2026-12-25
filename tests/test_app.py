"""Headless smoke test of the whole app (no browser).  Run: python tests/test_app.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from streamlit.testing.v1 import AppTest  # noqa: E402


def test_app_runs_and_workbench_reacts():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 7
    at.slider(key="wb_surgery").set_value(5).run()
    assert not at.exception, [e.value for e in at.exception]
    at.toggle(key="wb_storm").set_value(True).run()
    assert not at.exception, [e.value for e in at.exception]
    at.button(key="wb_reroll").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["wb_seed"] == 2


if __name__ == "__main__":
    test_app_runs_and_workbench_reacts()
    print("app smoke test ok")
