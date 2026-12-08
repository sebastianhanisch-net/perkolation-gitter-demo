"""Gemeinsame Einrichtung: der Wurzelordner steht im Importpfad; kleine Fixtures für die Mini-Instanzen (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import pytest

WURZEL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WURZEL))
sys.path.insert(0, str(WURZEL / "tests"))
sys.path.insert(0, str(WURZEL / "tools"))


@pytest.fixture(scope="session")
def tabellen():
    """Die eingefrorenen Messtabellen (data/prk_tables.json)."""
    import json

    return json.loads((WURZEL / "data" / "prk_tables.json").read_text(encoding="utf-8"))
