"""Browser acceptance. Run with Playwright and local Chrome in the Studio environment."""
import csv
import os
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from zipfile import ZipFile

import numpy as np
import pandas as pd
from playwright.sync_api import sync_playwright
from field_paper_controls import check_paper_controls


def recording(identifier, interval, count):
    rng = np.random.default_rng(40 + identifier)
    active = np.arange(count) % 200 < 100
    data = pd.DataFrame({"Timestamp": pd.date_range("2025-01-01", periods=count, freq=interval),
                         "Behaviour": np.where(active, "Walk", "Rest")})
    for axis in "xyz":
        data["Acc_" + axis] = rng.normal(size=count) + active
    return {"name": f"collar-{identifier}.csv", "mimeType": "text/csv", "buffer": data.to_csv(index=False).encode()}


def test_flow(page, url):
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
    page.set_default_timeout(45000)
    page.goto(url, wait_until="networkidle")

    def wait_for(condition, arg=None):
        # Playwright wait_for_function uses eval, blocked by the app's CSP.
        for _ in range(450):
            if page.locator("#alert").is_visible():
                raise AssertionError(page.locator("#alert").text_content())
            if page.evaluate(condition, arg):
                return
            page.wait_for_timeout(100)
        raise AssertionError(f"{condition}: {page.locator('body').inner_text()[:1500]}")

    def click(action):
        page.locator(f'[data-action="{action}"]').first.click()

    def navigate(key):
        page.locator(f'nav a[href="#{key}"]').click()
        wait_for("k=>state.page===k", arg=key)

    def check_complete():
        wait_for('!document.body.classList.contains("busy")')
        assert not page.locator("#alert").is_visible(), page.locator("#alert").text_content()
        assert not errors, errors

    assert page.locator(".model-choice").count() == 2
    assert page.locator('nav [aria-disabled="true"]').count() == 2
    navigate("method")
    page.get_by_text("Final XGBoost settings").wait_for()
    assert "400 boosting rounds" in page.locator("#step-content").inner_text()
    assert "140" in page.locator(".metrics").inner_text()
    navigate("inference")
    page.locator(".bands rect").first.wait_for()
    assert page.locator("#inference-run").is_disabled()
    assert not page.locator(".run-downloads").count()
    assert page.locator("#model option").count() == 4
    assert page.locator(".bands rect").count() == 287
    click("zoom-4")
    page.locator("#channel").select_option("1")
    click("run")
    wait_for("state.active != null")
    page.reload(wait_until="networkidle")
    page.locator('[data-action="export"]').first.wait_for()
    check_complete()
    click("export")
    with page.expect_download() as download:
        page.locator('#modal a[download]').filter(has_text="bouts.csv").click()
    assert len(pd.read_csv(download.value.path())) == 287
    page.keyboard.press("Escape")
    page.locator("#score-body").wait_for()
    assert page.locator(".reuse-warning").count() == 1
    assert page.evaluate("state.explorer.scores.matched") == 2376
    assert page.evaluate("state.explorer.scores.gap") == 2371
    assert page.locator(".observed rect").count() > 1
    click("zoom-16")
    page.locator('[data-zoom="16"].chosen').wait_for()
    page.locator("#compare-scope").select_option("view")
    wait_for("state.explorer.scores.scope.stop != null")
    with page.expect_download() as observations:
        page.locator('a[href*="/visible.csv"]').click()
    pairs = pd.read_csv(observations.value.path())
    assert len(pairs) == page.evaluate("state.explorer.scores.windows") < 310
    page.locator("#class-details summary").click()
    page.locator("#matrix-mode").select_option("shares")
    assert "%" in page.locator("#matrix").inner_text()
    page.locator("#score-threshold").fill("1")
    wait_for("state.explorer.scores.threshold===1")
    with page.expect_download() as snapshot:
        page.locator("#score-download").click()
    score = json.loads(snapshot.value.path().read_text())
    assert score["threshold"] == 1 and score["abstained"] > 0
    assert score["scored"] == ((pairs.confidence == 1) & pairs.observation_status.eq("matched")).sum()
    print("PASS observation gaps, visible CSV, confidence filter and scoped comparisons", flush=True)
    print("PASS example inference across reload, 287 exported bouts", flush=True)

    # Zoom and score filters must not trim or relabel the saved run.
    saved = page.locator("#inference-run").input_value()
    with page.expect_download() as export:
        page.locator(".run-downloads .ddmt").click()
    assert export.value.suggested_filename == f"ddmt-{saved[:8]}.csv"
    with export.value.path().open(encoding="utf-8", newline="") as f:
        ethogram = list(csv.reader(f))
    assert len(ethogram) == 17 + 287 and sum(int(row[2]) for row in ethogram[17:]) == 4749
    assert ethogram[17][:2] == ["14/03/2019", "14:35:03"] and ethogram[17][4:] == ["0.3", "0"]
    page.reload(wait_until="networkidle")
    page.locator("#inference-run").select_option(saved)
    page.locator("#score-body").wait_for()
    assert page.evaluate("state.view.id") == saved and page.evaluate("state.history.jobs.length") == 1
    with page.expect_download() as full:
        page.locator('.run-downloads a[href$="/predictions.csv"]').click()
    assert len(pd.read_csv(full.value.path())) == 4749
    check_complete()
    print("PASS DDMT, full CSV and saved inference after reload", flush=True)

    # A fresh tab has the sample only as an illustration, outside the user's training set.
    page.reload(wait_until="networkidle")
    navigate("training")
    assert page.locator('[data-action="run"]').is_disabled()
    click("synthetic")
    page.locator(".assignment").wait_for()
    check_complete()
    assert page.evaluate("sources()[0].synthetic && sources()[0].animals.length === 7")
    navigate("inference")
    assert page.evaluate("sample() && state.scope === 'study'")
    navigate("training")
    assert page.evaluate("sources()[0].synthetic")
    # Real imports replace synthetic selections without requiring a manual reset.
    click("upload")
    page.locator("#upload").set_input_files([recording(1, "96ms", 800), recording(2, "50ms", 1600)])
    click("import")
    page.locator(".assignment").nth(1).wait_for()
    check_complete()
    assert page.evaluate("sources().length === 2 && sources().every(s => !s.synthetic)")
    assert "native" in page.locator(".assignment").first.inner_text()
    assert "→ 10 Hz" in page.locator(".assignment").nth(1).inner_text()
    click("split-0")
    for i, animal in enumerate(["A", "B", "C"]):
        page.locator('[data-key="animal"]').nth(i).fill(animal)
    page.locator('[data-train="rounds"]').fill("3")
    page.locator('[data-train="device"]').select_option("cpu")
    click("run")
    wait_for("state.active != null")
    check_complete()
    page.locator('[data-action="local-eval"]').wait_for()
    click("local-eval")
    page.locator(".pr").wait_for()
    page.locator("#compare-scope").select_option("animal")
    wait_for("state.explorer.scores.scope.animal === 'A'")
    page.locator("#session").select_option("1")
    wait_for("state.explorer.scores.scope.animal === 'B'")
    assert page.evaluate("state.explorer.scores.accuracy === state.localEval.result.metrics.folds[1].oa")
    assert page.locator("tbody").last.locator("tr").count() == 3
    print("PASS native and resampled multi-import, three animal holdouts, local PR curves", flush=True)
    navigate("training")
    page.locator("#mode").select_option("finetune")
    assert page.locator("#model option").count() == 1
    click("run")
    wait_for("state.active != null")
    check_complete()
    click("use-model")
    page.locator(".gear").wait_for()
    assert page.locator("#model").input_value() == page.evaluate("state.job.id")
    assert "includes data from the last training run" in page.locator("#step-content").inner_text()
    click("upload")
    assert page.evaluate("document.querySelector('#drop').testModel === state.model")
    page.locator('#modal [data-action="dismiss"]').click()
    click("run")
    wait_for("state.active != null")
    check_complete()
    page.locator("#bouts").wait_for()
    assert page.evaluate("state.view.result.bout_count") >= 3
    page.locator("#session").select_option("2")
    wait_for("state.view.segment?.trace.id === 'C'")
    multiple = page.locator("#inference-run").input_value()
    assert page.locator("#inference-run option").count() == 2
    with page.expect_download() as archive:
        page.locator(".run-downloads .ddmt").click()
    with page.expect_download() as one:
        page.locator("#explorer .ddmt").click()
    with ZipFile(archive.value.path()) as files:
        assert len(files.namelist()) == 3
        assert files.read(files.namelist()[2]) == one.value.path().read_bytes()
    assert page.locator(".timeline").inner_text().startswith("Activity explorer")
    print("PASS continuation and local model inference", flush=True)
    navigate("evaluation")
    page.locator(".reuse-warning").wait_for()
    click("test-local")
    page.locator("#upload").set_input_files([recording(3, "100ms", 800)])
    click("import")
    wait_for("state.page==='predict' && !state.importing && state.ranges.length===1")
    click("attach-labels")
    page.locator("#label-file").set_input_files({
        "name": "observations.csv", "mimeType": "text/csv",
        "buffer": (b"animal_id,start,end,label\n"
                   b"collar-3,2025-01-01 00:00:00,2025-01-01 00:00:10,Walk\n"
                   b"collar-3,2025-01-01 00:00:15,2025-01-01 00:00:18,Rest\n")})
    page.locator("#attach").click()
    wait_for("state.labels?.intervals===2")
    click("run")
    wait_for("state.active != null")
    check_complete()
    page.locator("#score-body").wait_for()
    assert page.evaluate("state.explorer.scores.gap") == 67
    assert not page.locator(".reuse-warning").count()
    latest = page.locator("#inference-run").input_value()
    assert page.locator("#inference-run option").evaluate_all("list => list.map(o => o.value)") == [
        "", latest, multiple]
    page.locator("#inference-run").select_option(multiple)
    wait_for("id => state.view?.id === id && !state.importing", multiple)
    assert page.evaluate("state.ranges.length === 3 && !state.labels")
    page.locator("#inference-run").select_option(latest)
    wait_for("id => state.view?.id === id && !state.importing", latest)
    assert page.evaluate("state.ranges.length === 1 && state.labels.intervals === 2")
    assert latest in page.locator(".run-downloads .ddmt").get_attribute("href")
    print("PASS selected recording, ZIP and switching between custom inference runs", flush=True)
    navigate("evaluation")
    page.locator("#score-body").wait_for()
    assert page.evaluate("state.explorer.scores.scored") == 13
    assert page.locator("#evaluate option").count() == 4
    print("PASS separate test selection, external labels and local Evaluation", flush=True)

    navigate("paper")
    page.locator(".paper-chart").wait_for()
    wait_for('document.querySelector(".paper-chart").naturalWidth > 0')
    page.locator("#paper-session").wait_for()
    check_paper_controls(page)
    click("study-files")
    page.locator("#study-training").wait_for()
    assert page.locator("[data-study-animal]").count() == 7
    assert page.locator(".archive-list a").count() == 15
    page.locator("#all-study").uncheck()
    assert page.locator("#study-training").is_disabled()
    page.locator('[data-study-animal][value="DT3"]').check()
    assert "1 deer · 1 file" in page.locator("#study-count").text_content()
    page.locator("#study-inference").click()
    wait_for('state.page==="inference" && state.ranges.length===1 && !state.importing')
    check_complete()
    assert page.evaluate("sources()[0].study_id") == "172_DT3"
    assert page.evaluate("sources()[0].animals") == ["DT3"]
    navigate("paper")
    assert page.locator(".scorecell").count() == 70
    assert page.locator(".record-list tbody tr").count() == 15
    assert page.locator("#paper-model option").count() == 20
    page.locator("#paper-task").select_option("7")
    page.locator("#paper-metric").select_option("accuracy")
    click("paper-model-motion-random_forest")
    click("paper-view-14")
    assert page.locator("#paper-session").input_value() == "14"
    assert page.locator(".trial-time svg path").count() == 14
    with page.expect_download() as export:
        click("series-export")
    timeline = pd.read_csv(export.value.path())
    assert timeline.duration_seconds.sum() == page.evaluate("state.series.sessions[14].windows")
    assert set(timeline.animal) == {"DT7"} and set(timeline.model) == {"motion-random_forest"}
    page.locator("#paper-model").select_option("motion-6")
    page.locator("#paper-session").select_option("2")
    assert "42.93%" in page.locator("#record-focus").inner_text()
    click("eval-motion-6")
    for option in page.locator("#evaluate optgroup").first.locator("option").all():
        page.locator("#evaluate").select_option(option.get_attribute("value"))
        assert page.locator(".pr polyline").count() in (6, 7)
    page.goto(url, wait_until="networkidle")
    navigate("inference")
    assert page.evaluate("state.device") == "auto"
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for i in (1, 2):
            parent = root / f"Deer-{i}"
            parent.mkdir()
            (parent / "record.csv").write_bytes(recording(i, "96ms", 800)["buffer"])
        (root / "notes.md").write_text("Ignore")
        (root / "invalid.txt").write_text("Unrelated")
        (root / "repeat.csv").write_bytes((root / "Deer-1/record.csv").read_bytes())
        click("upload")
        page.locator("#folder").set_input_files(root)
        page.locator("#folder-ids").check()
        with page.expect_response(lambda r: "invalid.txt" in r.url) as rejected:
            click("import")
        page.locator(".import-note").wait_for()
        assert rejected.value.status == 422
        # Chromium also logs the expected HTTP failure for the unrelated TXT.
        errors[:] = [e for e in errors if "the server responded with a status of 422" not in e]
        check_complete()
        assert "3 skipped" in page.locator(".import-note").inner_text()
        assert page.evaluate("state.ranges.map(r=>r.animal)") == ["Deer-1", "Deer-2"]
        click("report")
        with page.expect_download() as report:
            click("download-report")
        assert "Identical sensor data" in report.value.path().read_text()
        page.keyboard.press("Escape")
        page.reload(wait_until="networkidle")
        page.evaluate("location.hash='history'")
        page.locator('[data-action^="collection-"]').first.click()
        wait_for("state.ranges.length===2 && state.page==='inference'")
        assert page.evaluate("state.ranges.map(r=>r.animal)") == ["Deer-1", "Deer-2"]
        print("PASS folder import, duplicate handling, report and saved selection", flush=True)
    page.set_viewport_size({"width": 390, "height": 844})
    for key in ["models", "method", "paper", "inference", "training", "predict", "evaluation", "history", "setup"]:
        page.evaluate("k=>location.hash=k", key)
        wait_for("k=>state.page===k", arg=key)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1"), key
    click("probe")
    page.locator("#benchmark-panel[data-status=completed]").wait_for(timeout=330000)
    assert page.evaluate("state.hardware.benchmark_ms.cpu") > 0
    check_complete()
    print("PASS 20 model views, paper figure, mobile layout and hardware probe", flush=True)


def run_browser(test):
    with tempfile.TemporaryDirectory() as workspace, sync_playwright() as pw:
        service = subprocess.Popen([sys.executable, "-m", "validation_studio", "--port", "0",
                                    "--data-dir", workspace], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   encoding="utf-8", errors="replace")
        try:
            for line in service.stdout:
                match = re.search(r"Studio is ready: (http\S+)", line)
                if match:
                    break
            else:
                raise RuntimeError("Local server failed to start")
            threading.Thread(target=service.stdout.read, daemon=True).start()
            browser = pw.chromium.launch(executable_path=os.environ.get("STUDIO_CHROME") or shutil.which("google-chrome"))
            test(browser.new_page(), match.group(1))
            browser.close()
        finally:
            service.terminate()
            service.wait(timeout=15)


if __name__ == "__main__":
    run_browser(test_flow)
