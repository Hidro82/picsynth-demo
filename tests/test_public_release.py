"""Source archive contents."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_source_archive_contents():
    spec = importlib.util.spec_from_file_location("release", ROOT / "scripts/build_release.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    names = {p.relative_to(ROOT).as_posix() for p in module.release_files()}
    allowed_roots = {
        "src", "tests", "scripts", "recipes", "examples", "LICENSE", "LICENSE-DATA",
        "CITATION.cff", ".zenodo.json", "README.md", "THIRD_PARTY_NOTICES.md",
        "pyproject.toml", "MANIFEST.in", ".gitignore", ".gitattributes",
    }
    assert {n.split("/")[0] for n in names} <= allowed_roots
    assert {n for n in names if n.endswith(".md")} == {
        "README.md", "THIRD_PARTY_NOTICES.md",
    }
    assert {n for n in names if n.startswith("scripts/")} == {
        "scripts/build_release.py", "scripts/plan_data_curve.py",
    }
    assert "tests/test_bundled_demo.py" in names
    assert {n for n in names if n.endswith(".gds")} == {"examples/demo/demo.gds"}
    assert all(n.startswith("examples/demo/") for n in names if n.startswith("examples/"))
    assert {p.name for p in (ROOT / "examples").iterdir()} == {"demo"}
    assert not any(n.endswith((".pt", ".npz")) for n in names)
    assert {n for n in names if n.endswith((".jpg", ".svg"))} == {
        *{f"examples/demo/images/{p['id']}.jpg" for p in json.loads((ROOT / "examples/demo/CHECKS.json").read_text())["photos"]},
        "examples/demo/previews/layout.svg", "examples/demo/previews/photos_and_masks.jpg",
        "examples/demo/previews/acquisition_modes.jpg",
    }
    assert "examples/demo/dataset.yaml" in names
    assert "examples/demo/dataset_tiny.yaml" in names
    assert "examples/demo/GROUPS.json" in names
