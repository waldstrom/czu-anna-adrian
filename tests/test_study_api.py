"""Faithful ZIP import, disclosed timing reconstruction and source-line audits."""
import csv
import hashlib
import io
from pathlib import Path
import zipfile

from fastapi.testclient import TestClient
import pytest

from validation_studio.server import create_app


def study_csv():
    content = io.StringIO(newline="")
    writer = csv.writer(content)
    writer.writerow(["Animal_ID", "Category", "Bookmark number", "Acc_x", "Acc_y", "Acc_z", "Mag_x", "Mag_y", "Mag_z", "Date", "Time hh:mm:ss", "Total secs"])
    for identity in ["168_DT2", "168_DT5"]:
        for second, count in [(0, 10), (1, 11)]:
            for sample in range(count):
                writer.writerow([identity, "Resting" if second == 0 else "Foraging", second + 1,
                    sample / 100, .2, 1., .4, .5, .6, "13/08/2024", f"12:00:0{second}", 43200 + second])
    return content.getvalue().encode()


def zip_bytes(members):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return data.getvalue()


def test_zip_import_selects_combined_member_with_explicit_derived_time_and_no_row_loss(tmp_path):
    source = study_csv()
    archive = zip_bytes({"merge_train_data_ID/XGB_all_logger.csv": source,
                         "merge_train_data_ID/logger_component.csv": source})
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1") as client:
        bootstrap = client.get("/api/bootstrap").json()
        client.headers["X-Studio-Token"] = bootstrap["session_token"]
        response = client.post("/api/datasets", files={"file": ("study.zip", archive, "application/zip")})
        assert response.status_code == 200, response.text
        dataset = response.json()
        assert dataset["inspection"]["row_count"] == 42
        assert dataset["sha256"] == hashlib.sha256(source).hexdigest()
        assert dataset["source_provenance"]["selected_member"] == "merge_train_data_ID/XGB_all_logger.csv"
        assert (tmp_path / "datasets" / dataset["id"] / "input.csv").read_bytes() == source
        profile = dataset["profile"]
        assert profile["recognized"]
        assert profile["readiness"]["status"] == "ready" and profile["readiness"]["can_run"]
        assert profile["timing"]["histogram"] == {"10": 2, "11": 2}
        assert profile["config"]["animal_id_policy"] == "logger_individual_suffix"
        assert profile["config"]["timestamp_policy"] == "uniform_within_second"
        assert {row["animal_id"] for row in profile["identity"]["crosswalk"]} == {"DT2", "DT5"}
        audit_files = {item["filename"]: item for item in profile["audit_files"]}
        assert {"timestamp_row_audit.csv", "timestamp_reconstruction_audit.json", "repeated_sensor_rows.csv",
                "source_blocks.csv", "overlapping_source_blocks.csv"} == set(audit_files)
        for filename, item in audit_files.items():
            exported = client.get(item["url"])
            assert exported.status_code == 200, exported.text[:200]
            assert hashlib.sha256(exported.content).hexdigest() == item["sha256"]
        row_audit = list(csv.DictReader(io.StringIO(client.get(audit_files["timestamp_row_audit.csv"]["url"]).text)))
        assert len(row_audit) == 42
        assert client.get(f"/api/datasets/{dataset['id']}/source-audit/input.csv").status_code == 404
        config = bootstrap["config"]
        for key, value in profile["config"].items():
            if isinstance(value, dict) and isinstance(config.get(key), dict): config[key].update(value)
            else: config[key] = value
        config["expected_animals"] = 2
        audit = client.post(f"/api/datasets/{dataset['id']}/audit", json={"config": config}).json()
        assert audit["ok"], audit
        assert audit["summary"]["row_count"] == 42
        assert (tmp_path / "datasets" / dataset["id"] / "input.csv").read_bytes() == source
        config["timestamp_policy"] = "exact"
        audit = client.post(f"/api/datasets/{dataset['id']}/audit", json={"config": config}).json()
        assert not audit["ok"]
        assert "duplicate_timestamp" in {item["code"] for item in audit["errors"]}
        config["timestamp_policy"] = "ordered_samples_within_second"
        audit = client.post(f"/api/datasets/{dataset['id']}/audit", json={"config": config}).json()
        assert "timestamp_reconstruction" in {item["code"] for item in audit["errors"]}


@pytest.mark.parametrize("members", [{"a.csv": b"x\n1\n", "b.csv": b"x\n2\n"},
                                     {"../XGB_all_logger.csv": b"x\n1\n"}])
def test_ambiguous_or_unsafe_archives_are_not_imported(tmp_path, members):
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1") as client:
        client.headers["X-Studio-Token"] = client.get("/api/bootstrap").json()["session_token"]
        response = client.post("/api/datasets", files={"file": ("study.zip", zip_bytes(members), "application/zip")})
        assert response.status_code == 422
        assert not list((tmp_path / "datasets").iterdir())
