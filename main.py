import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def main():
    import subprocess

    app_path = Path(__file__).parent / "app.py"
    subprocess.run(["streamlit", "run", str(app_path)])


if __name__ == "__main__":
    main()
