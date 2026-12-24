"""Keep public documentation and native model schemas aligned with the application."""
import json
from pathlib import Path
import re

import pandas as pd
import pytest

from deer_studio import __version__
from deer_studio.features import feature_spec

ROOT = Path(__file__).resolve().parents[1]


def test_version_and_citation():
    text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    archive = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    paper = (ROOT / "deer_studio/static/field_paper.js").read_text(encoding="utf-8")
    assert archive["version"] == __version__
    assert f"version: {__version__}" in text
    assert f"v{__version__}" in readme
    assert __version__ in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    names = re.findall(r"family-names: (.*)\n\s+given-names: (.*)", text.split("references:")[1])
    assert len(names) == 9
    for source in (readme, paper, archive["description"]):
        positions = [source.index(f"{first} {last}") for last, first in names]
        assert positions == sorted(positions)
    doi = re.search(r"^doi: (.+)$", text, re.M)[1]
    assert doi in readme and doi in paper and doi in archive["notes"]
    assert "license-url:" in text and (ROOT / "LICENSE").is_file()


@pytest.mark.parametrize("family,filename,width", [
    ("motion", "continuous-context-feature-definitions.csv", 140),
    ("posture-no-mag", "posture-feature-definitions.csv", 107),
])
def test_feature_dictionaries(family, filename, width):
    table = pd.read_csv(ROOT / "docs" / filename)
    assert len(table) == width
    for suffix in ("", "-6"):
        bundle = json.loads((ROOT / "models" / (family + suffix) / "model.json").read_text(encoding="utf-8"))
        assert table.feature.tolist() == bundle["feature_names"]
        spec = pd.DataFrame(feature_spec(bundle["config"]))
        for name in ("feature", "source", "family", "formula", "units"):
            assert table[name].fillna("").tolist() == spec[name].fillna("").tolist()


def test_document_links():
    documents = [ROOT / "README.md", ROOT / "CHANGELOG.md", ROOT / "REPRODUCIBILITY.md"]
    for folder in ("docs", "models", "example_data", "reproduction"):
        documents.extend((ROOT / folder).glob("*.md"))
    for doc in documents:
        for dest in re.findall(r'\]\(([^)]+)\)', doc.read_text(encoding="utf-8")):
            if dest.startswith(("https://", "http://")):
                continue
            name, _, anchor = dest.partition("#")
            target = doc.parent / name if name else doc
            assert target.exists(), (doc.name, dest)
            if anchor:
                headings = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), flags=re.M)
                ids = [re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings]
                assert anchor in ids, (doc.name, dest)
