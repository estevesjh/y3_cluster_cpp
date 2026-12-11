"""Read a CosmoSIS values file for the tests.

The model numbers live in the values file (and reach the modules through
the datablock); the tests read them from there instead of keeping copies.
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PAPER_BASELINE = REPO / "paper_baseline" / "values_paper_baseline.ini"


def read_values(path=PAPER_BASELINE):
    """{(section, name): start value}: the single number of a fixed
    parameter, the middle one of a ``min start max`` triple."""
    values, section = {}, None
    for raw in Path(path).read_text().splitlines():
        line = raw.split(";")[0].split("#")[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            continue
        name, _, text = line.partition("=")
        numbers = [float(token) for token in text.split()]
        if len(numbers) not in (1, 3):
            raise ValueError(f"{path}: cannot read [{section}] {line!r}")
        values[section, name.strip()] = numbers[len(numbers) // 2]
    return values


def fill_block(block, values, sections):
    """Copy the listed sections of ``values`` into a datablock-like object."""
    for (section, name), value in values.items():
        if section in sections:
            block[section, name] = value
    return block
