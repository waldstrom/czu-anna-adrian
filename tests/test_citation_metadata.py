"""Check the software credits separately from the manuscript author list."""
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def test_software_and_manuscript_credits():
    archive = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    software, paper = (ROOT / "CITATION.cff").read_text(encoding="utf-8").split("references:")
    creators = archive["creators"]
    researchers = archive["contributors"]
    assert [(p["name"], p["type"]) for p in creators] == [
        ("Pilská, Anna", "ContactPerson"), ("Meyer, Adrian F.", "ProjectLeader"),
    ]
    assert len(researchers) == 7 and all(p["type"] == "Researcher" for p in researchers)
    assert len({p["orcid"] for p in creators + researchers}) == 9

    def credits(section):
        rows = re.findall(
            r"family-names: (.+)\n\s+given-names: (.+)\n\s+orcid: https://orcid.org/([\dX-]{19})",
            section,
        )
        return [(f"{family}, {given}", orcid) for family, given, orcid in rows]

    assert credits(software) == [(p["name"], p["orcid"]) for p in creators]
    byline = [creators[0], *researchers, creators[1]]
    assert credits(paper) == [(p["name"], p["orcid"]) for p in byline]
    assert f"title: {archive['title']}" in software
    doi = re.search(r"^doi: (10\.5281/zenodo\.\d+)$", software, re.MULTILINE)
    assert doi and doi[1] in archive["notes"] and doi[1] not in paper
