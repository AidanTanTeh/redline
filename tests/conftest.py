import pytest


@pytest.fixture(autouse=True)
def fixed_terminal_width(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test prints as CI does, at 80 columns, whatever the developer's terminal is.

    A test that needs another width sets COLUMNS itself, which overrides this.
    """
    monkeypatch.setenv("COLUMNS", "80")
