import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def requirement_pins(path):
    pins = {}
    for line in path.read_text().splitlines():
        entry = line.split("#", 1)[0].strip()
        if not entry or entry.startswith("-"):
            continue
        name, version = entry.split("==", 1)
        pins[name.lower().replace("_", "-")] = version.strip()
    return pins


def test_pyproject_pins_match_requirement_files():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    groups = project["dependency-groups"]
    expected = {}
    for requirements in ("requirements.txt", "requirements-dev.txt"):
        expected.update(requirement_pins(ROOT / requirements))
    actual = {}
    for group in groups.values():
        for item in group:
            if isinstance(item, str) and "==" in item:
                name, version = item.split("==", 1)
                actual[name.lower().replace("_", "-")] = version
    assert actual == expected
