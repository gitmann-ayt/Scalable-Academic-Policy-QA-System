"""
Roadmap entrypoint for the Streamlit UI.
Run with: streamlit run main.py
"""

from pathlib import Path
import runpy


UI_APP_PATH = Path(__file__).parent / "ui" / "app.py"

# Execute the UI script on every Streamlit rerun.
runpy.run_path(str(UI_APP_PATH), run_name="__main__")
