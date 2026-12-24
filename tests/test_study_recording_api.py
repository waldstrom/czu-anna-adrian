"""Study downloads and local imports of the archived animal recordings."""
import hashlib

from fastapi.testclient import TestClient
import pytest

from deer_studio import field_api
from deer_studio.runtime import read_json, write_json
from deer_studio.server import create_app

STUDY = "/api/field/study/"
SOURCES = "/api/field/sources"


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1") as session:
        session.headers["X-Studio-Token"] = session.get("/api/bootstrap").json()["session_token"]
        yield session


def test_downloads_are_the_original_files_and_share_the_inventory(client):
    inventory = client.get(STUDY + "recordings.json").json()
    archive = client.get(STUDY + "archive.json").json()
    assert len(inventory["animals"]) == 7
    names = [r["id"] + ".txt" for animal in inventory["animals"].values() for r in animal["recordings"]]
    assert len(names) == len(set(names)) == 15
    assert {f"revision-dataset/{name}" for name in names} == {key for key in archive if key.endswith(".txt")}
    for name in names:
        response = client.get(STUDY + name, headers={"Range": "bytes=0-63"})
        assert response.status_code in (200, 206)
        with (field_api.SAMPLE.parent / name).open("rb") as stream:
            assert response.content[:64] == stream.read(64)
        assert name in response.headers["content-disposition"]
    workbook = "explanation_revision_data.xlsx"
    assert hashlib.sha256(client.get(STUDY + workbook).content).hexdigest() == archive[workbook]
    preview = client.get(STUDY + "preview.json").json()
    assert preview["audit"]["sha256"] == archive[f"revision-dataset/{field_api.SAMPLE.name}"]


def test_import_real_study_sessions_together_including_the_sample(client):
    collection = "7a" * 16
    archive = client.get(STUDY + "archive.json").json()
    for stem, animal, rows in [("032_DT1_3", "DT1", 46748), ("172_DT3", "DT3", 110743)]:
        response = client.post(SOURCES, params={"study_id": stem, "collection": collection})
        assert response.status_code == 200, response.text
        info = response.json()
        assert info["study_id"] == stem and info["name"] == f"{stem}.txt"
        assert info["study_codes"] and not info["example"] and not info["needs_id"]
        assert info["collection"] == collection and info["animals"] == [animal]
        assert info["source_rows"] == info["rows"] == rows and info["labelled_rows"] > 0
        assert info["sha256"] == info["raw_sha256"] == archive[f"revision-dataset/{stem}.txt"]
        assert client.get(f"{SOURCES}/{info['id']}/source.json").json() == info
    history = client.get("/api/field/history").json()["sources"]
    assert {s["study_id"] for s in history} == {"032_DT1_3", "172_DT3"}
    sample = client.post(SOURCES, params={"sample": True, "stop": 50}).json()
    assert sample["example"] and sample["source_rows"] == 50


def test_modified_or_unknown_study_data_is_never_published(client, tmp_path, monkeypatch):
    archive = read_json(field_api.EXAMPLES / "archive.json")
    folder = tmp_path / "originals"
    (folder / "revision-dataset").mkdir(parents=True)
    monkeypatch.setattr(field_api, "EXAMPLES", folder)
    write_json(folder / "archive.json", archive)
    path = folder / "revision-dataset" / "032_DT1_3.txt"
    path.write_bytes(b"damaged")
    for response in [client.get(STUDY + path.name), client.post(SOURCES, params={"study_id": path.stem}),
                     client.post(SOURCES, params={"sample": True})]:
        assert response.status_code == 409 and "Checksum mismatch" in response.text
    (path.parent / "123_DT1.txt").write_bytes(b"unlisted")
    for name in ("123_DT1.txt", "168_DT2.txt", "unlisted.zip", "README.md", "model.ubj"):
        assert client.get(STUDY + name).status_code == 404
    for stem in ("123_DT1", "168_DT2", "032_DT1_3.txt", "../032_DT1_3", "archive"):
        assert client.post(SOURCES, params={"study_id": stem}).status_code in (404, 422)
    assert client.get("/api/field/history").json()["sources"] == []


def test_named_study_import_is_always_a_complete_local_source(client):
    for incompatible in [{"sample": True}, {"start": 1}, {"stop": 20}, {"name": "fake.txt"}, {"rate": 50}]:
        response = client.post(SOURCES, params={"study_id": "032_DT1_3", **incompatible})
        assert response.status_code == 422
    assert client.post(SOURCES, params={"study_id": "032_DT1_3"}, content=b"external").status_code == 422
    assert client.get("/api/field/history").json()["sources"] == []


@pytest.mark.parametrize("name", ["overall.csv", "classes.csv", "animals.csv"])
def test_roc_auc_exports_are_distinct_from_classification_tables(client, name):
    alias = "roc_auc_" + name
    response = client.get(STUDY + alias)
    assert response.status_code == 200
    assert response.content == (field_api.MODELS / "roc_auc" / name).read_bytes()
    assert alias in response.headers["content-disposition"]
    assert client.get(STUDY + "roc_auc_evaluation.json").status_code == 404


@pytest.mark.parametrize("name", ["CITATION.cff", "LICENSE"])
def test_study_metadata_downloads_match_the_distribution(client, name):
    response = client.get(STUDY + name)
    assert response.status_code == 200
    assert response.content == (field_api.PROJECT / name).read_bytes()
    assert name in response.headers["content-disposition"]
    assert client.get(STUDY + ".gitignore").status_code == 404
