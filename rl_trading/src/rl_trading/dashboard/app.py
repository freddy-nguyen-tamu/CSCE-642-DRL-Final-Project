from pathlib import Path


STYLE_PATH = Path(__file__).with_name("styles.css")


def load_styles():
    """Load shared styles and centralize presentation."""
    return STYLE_PATH.read_text(encoding="utf_8")


def main():
    """Render results and keep research logic outside UI."""
    # TODO and load saved metrics figures and backtests.
    # TODO but never train models inside the dashboard.
    # TODO therefore keep the interface reproducible.
    raise NotImplementedError


if __name__ == "__main__":
    main()
