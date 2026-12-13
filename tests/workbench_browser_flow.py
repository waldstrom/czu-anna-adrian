"""Browser interaction contract for the actual progressive-workbench client.

Uses deterministic HTTP fixtures, not study fits. It checks actions, data/phase
identity, preserved notes, safe rendering and responsive layout in Chromium.
Run with: python tests/workbench_browser_flow.py
Use an installed Playwright Chromium, or set CHROMIUM_EXECUTABLE to a real binary.
"""
from __future__ import annotations

from copy import deepcopy
import json
import mimetypes
import os
from pathlib import Path
import tempfile
import sys

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from validation_studio import workbench

STATIC = ROOT / "validation_studio/static"
RUN = "b" * 32
LEGACY = "c" * 32
DATA = "a" * 32
OLD_DATA = "d" * 32
IDS = ["local", "context", "motion", "weighted", "rare-phase", "pooled", "raw-motion"]
CATALOG = workbench.catalog()
PAPER = [row["id"] for row in CATALOG if row["default_selected"]]
DEFAULTS = workbench.defaults()
BY_ID = {row["id"]:row for row in CATALOG}
SOURCE = {"available": True, "file_count": 15, "total_bytes": 592000000}
DATASETS = [{"id": DATA, "filename": "Revised continuous recordings.csv", "created_at": "2026-12-12T22:00:00Z", "profile": {"profile_id": "red-deer-continuous-revision-v1"}},
            {"id": OLD_DATA, "filename": '<img src=x onerror="window.pwned=true">.csv', "created_at": "2026-12-11T20:00:00Z", "profile": {"profile_id": "original"}}]


def run_fixture():
    """A saved seven-screen workbench record from before paper comparisons."""
    stages = []
    for i, key in enumerate(IDS):
        quick = {"status": "completed" if i < 2 else "running" if i == 2 else "pending", "artifacts_path": "screening/" + key}
        if i < 2:
            quick.update(report_html=f"screening/{key}/index.html", result={"summary": {"outer_folds": 1}, "folds": [{"test_animals": ["DT1", "DT5"]}],
                "metrics": {"xgboost": {"pooled": {"macro_f1": .61 + i*.02, "n_windows": 8000, "per_class": [{"label": "Running", "support": 24, "recall": .25, "precision": .30}]}}}})
        stages.append({**BY_ID[key], "features": 49 if i == 0 else 104 if i == 1 else 140, "classes": 6 if i == 5 else 7,
                       "screening": quick, "cv": {"status": "pending", "artifacts_path": "cv/" + key}})
    return {"id": RUN, "kind": "workbench", "filename": DATASETS[0]["filename"], "dataset_id": DATA, "status": "running", "created_at": "2026-12-12T23:00:00Z", "updated_at": "2026-12-12T23:01:00Z",
            "progress": {"message": "Screening 3 / 7: motion", "phase": "screening"},
            "plan": {"stages": deepcopy(stages), "options": {"trials": 24, "inner_splits": 3}, "source": {"sha256": "1"*64}, "screening": {"animal_ids": ["DT1", "DT5"]}},
            "result": {"stages": stages, "workbench_packet": {"report_html": "workbench/index.html"}},
            "controls": {"auto_cv": True, "order": IDS[:], "stages": {key: {"screening": "run", "cv": "run", "cv_requested": False, "decision": "undecided", "note": ""} for key in IDS}, "history": []}}


def paper_fixture():
    run = run_fixture()
    run["plan"]["screening"] = {"animal_ids": ["DT5"], "ranking": [
        {"animal_id": animal, "distance": distance, "eligible": eligible, "classes_present": 7, "labelled_seconds": 8500}
        for animal, distance, eligible in [("DT5", .08, True), ("DT2", .31, True), ("DT1", .55, False)]
    ]}
    run["controls"]["order"] = PAPER[:]
    run["controls"]["stages"] = {k: {"screening": "run", "cv": "run", "cv_requested": False} for k in PAPER}
    run["progress"] = {"phase": "cv", "message": "Posture model · training fold 2"}
    run["result"]["workbench_packet"]["paper"] = {"report_html": "paper/index.html",
        "csv": "paper/comparisons.csv", "json": "paper/comparisons.json", "completed": 4, "total": 14, "screen_only": 6}
    stages, decisions = [], {}
    for key in PAPER:
        variant = key.removesuffix("-6")
        screen_only = variant in ("combined", "gait", "posture-no-mag")
        decision = {"promote": not screen_only, "reason": "Predefined paper comparison.", "delta_f1": None}
        scores = {"xgboost": {"pooled": {"macro_f1": .72, "n_windows": 4200}}}
        if variant == "motion":
            scores["random_forest"] = {"pooled": {"macro_f1": .68, "n_windows": 4200}}
        screen = {"status": "completed", "verified": True, "report_html": f"screening/{key}/index.html",
            "result": {"metrics": scores, "folds": [{"test_animals": ["DT5"]}]}}
        cv = {"status": "pending", "artifacts_path": f"cv/{key}"}
        if variant == "motion":
            cv.update(status="completed", verified=True, completed_folds=7, report_html=f"cv/{key}/index.html",
                result={"metrics": scores, "inference": {"archive": "inference_bundle.zip",
                "models": list(scores), "sha256": "a"*64}})
        elif screen_only:
            cv["status"] = "screen_only"
            decision.update(reason="Mean gain below 0.005.", delta_f1=.001)
        elif variant == "posture":
            decision.update(reason="Selected with mean gain +0.010.", delta_f1=.01)
        stages.append({**BY_ID[key], "classes": 6 if key.endswith("-6") else 7, "screening": screen, "cv": cv})
        decisions[key] = decision
    run["result"]["selection"] = {"enabled": True, "winner": "posture", "decisions": decisions}
    run["plan"]["stages"] = deepcopy(stages)
    run["result"]["stages"] = stages
    return run


def main():
    requests = []
    fixture = {"run": None, "preparation": None, "start_error": None, "token": "session", "instance": "test-instance"}
    legacy = {"id": LEGACY, "filename": "XGB_all_logger.csv", "kind": "overnight", "status": "running", "created_at": "2026-12-11T19:00:00Z", "result": {"stages": [{"id": "no-magnetometer", "label": "Remove magnetometer", "status": "completed", "report_html": "stages/no-magnetometer/publication/report.html"}]}}
    checks = []
    def passed(label):
        checks.append(label)
        print("PASS", label)

    with sync_playwright() as p:
        launch = {"headless": True, "args": ["--no-sandbox"]}
        if os.environ.get("CHROMIUM_EXECUTABLE"):
            launch["executable_path"] = os.environ["CHROMIUM_EXECUTABLE"]
        browser = p.chromium.launch(**launch)
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))

        def handler(route):
            req = route.request
            from urllib.parse import urlparse
            path = urlparse(req.url).path
            value, status = {}, 200
            if path.startswith("/api/"):
                body = json.loads(req.post_data) if req.post_data and req.headers.get("content-type", "").startswith("application/json") else None
                requests.append({"path": path, "method": req.method, "body": body, "headers": req.headers})
                if path == "/api/bootstrap": value = {"session_token": fixture["token"], "service": {"instance_id": fixture["instance"], "version": "test"}}
                elif path == "/api/workbench": value = {"catalog": CATALOG, "datasets": DATASETS, "run": fixture["run"], "runs": [fixture["run"]] if fixture["run"] else [], "legacy_runs": [legacy], "source": SOURCE, "preparation": fixture["preparation"], "defaults": DEFAULTS}
                elif path == "/api/workbench/start":
                    if fixture["start_error"]: status, value = 422, {"detail": fixture["start_error"]}
                    else:
                        fixture["preparation"] = {"id": "prep", "status": "running", "progress": {"message": "Preparing the revised source"}}
                        value = {"preparation": fixture["preparation"]}
                elif path == f"/api/runs/{RUN}/workbench-recover":
                    run = fixture["run"]
                    assert run["status"] == "paused" and body == {"stage_id":"local"}
                    run["result"]["stages"][0]["cv"].update(status="completed", verified=True, error=None,
                        report_html="cv/local/index.html")
                    run["recoverable_cv"] = []
                    value = run
                elif path == f"/api/runs/{RUN}/workbench-control":
                    run = fixture["run"]
                    c = run["controls"]
                    a = body["action"]
                    if a in {"pause", "resume", "skip"}:
                        c["stages"][body["stage_id"]][body["phase"]] = {"pause": "pause", "resume": "run", "skip": "skip"}[a]
                    elif a == "queue_cv": c["stages"][body["stage_id"]].update(cv="run", cv_requested=True)
                    elif a == "set_auto_cv": c["auto_cv"] = body["auto_cv"]
                    elif a == "reorder": c["order"] = body["order"]
                    elif a == "decision": c["stages"][body["stage_id"]].update(decision=body["decision"], note=body["note"])
                    c["history"].append({"at": "2026-12-12T23:02:00Z", **body})
                    value = run
                elif path == f"/api/runs/{RUN}/pause": fixture["run"]["status"] = "pausing"; value = fixture["run"]
                elif path == f"/api/runs/{RUN}/resume": fixture["run"]["status"] = "running"; value = fixture["run"]
                elif path == f"/api/runs/{LEGACY}/pause": legacy["status"] = "pausing"; value = legacy
                elif path == f"/api/runs/{LEGACY}/resume": legacy["status"] = "running"; value = legacy
                elif path == f"/api/runs/{RUN}": value = fixture["run"]
                elif path == f"/api/runs/{LEGACY}": value = legacy
                elif "/view/" in path:
                    route.fulfill(status=200, content_type="text/html", headers={"Content-Security-Policy": "default-src 'self'; frame-ancestors 'self'"}, body=f"<!doctype html><html><title>Report fixture</title><body><h1>Actual report view</h1><p>{path}</p></body></html>")
                    return
                elif path == "/api/overnight": value = {"datasets": [], "runs": [], "plan": {"ok": True, "stages": []}, "default_hours": 12, "threads": 4, "study_available": False}
                elif path == "/api/revision-lab": value = {"source": SOURCE, "run": None, "preparation": None}
                else: status, value = 404, {"detail": "Unknown fixture route: " + path}
                route.fulfill(status=status, content_type="application/json", body=json.dumps(value))
                return
            name = path.removeprefix("/static/") if path.startswith("/static/") else path.lstrip("/")
            asset = STATIC / name
            if asset.is_file(): route.fulfill(status=200, content_type=mimetypes.guess_type(asset)[0] or "text/plain", body=asset.read_bytes())
            else: route.fulfill(status=404, body="not found")

        page.route("**/*", handler)
        page.goto("http://127.0.0.1:9876/overnight.html")
        page.wait_for_function("window.WorkbenchStudio?.getState().ready && !window.WorkbenchStudio.getState().busy")
        assert page.locator("#wb-experiment-list .wb-experiment").count() == len(PAPER) == 18
        assert not page.locator("#legacy-workflow").get_attribute("open")
        assert page.locator("#wb-start").is_enabled()
        assert page.locator("#wb-screening-count").input_value() == "1"
        assert page.locator("#wb-smart-cv").is_checked()
        assert page.locator("#wb-trials").input_value() == str(DEFAULTS["trials"])
        assert not {"no-vedba", "axes-only"}.intersection(BY_ID)
        assert not [r for r in requests if r["method"] == "POST"]
        assert page.locator("#wb-legacy-select").input_value() == LEGACY
        assert "shares Studio" in page.locator("#wb-current-progress").inner_text()
        assert page.locator('[data-wb-action="legacy-blocker-pause"]').is_enabled()
        passed("First launch exposes both paper tasks with one representative holdout and no automatic start")

        page.locator("#wb-start").click()
        page.wait_for_function("!window.WorkbenchStudio.getState().busy")
        starts = [r for r in requests if r["path"] == "/api/workbench/start"]
        assert len(starts) == 1
        assert starts[0]["body"]["experiment_ids"] == PAPER
        assert starts[0]["body"]["screening_animal_count"] == 1
        assert starts[0]["body"]["smart_cv"] is True
        assert starts[0]["body"]["auto_cv"] is True
        assert starts[0]["headers"]["x-studio-token"] == "session"
        assert page.locator("#wb-start").is_disabled()
        assert not [r for r in requests if r["path"] == "/api/revision-lab/start"]
        passed("One click requests both paper tasks with smart CV and blocks duplicate starts")

        fixture["run"] = run_fixture()
        fixture["preparation"] = {"id": "prep", "status": "completed", "run_id": RUN, "dataset_id": DATA}
        page.evaluate("window.dispatchEvent(new Event('focus'))")
        page.wait_for_function("window.WorkbenchStudio.getState().run?.id === '" + RUN + "'")
        page.wait_for_selector("#wb-report-frame:not([hidden])")
        assert "2 / 7" in page.locator("#wb-current-progress").inner_text()
        page.locator('[data-experiment="local"] [data-wb-action="report"][data-phase="screening"]').click()
        assert "quick screening" in page.locator("#wb-report-title").inner_text()
        assert page.locator("#wb-report-frame").get_attribute("sandbox") == "allow-scripts allow-downloads"
        assert f"/api/runs/{RUN}/view/screening/local/index.html" in page.locator("#wb-report-frame").get_attribute("src")
        assert page.frame_locator("#wb-report-frame").locator("h1").inner_text() == "Actual report view"
        passed("Early report pages open inside the main workspace while later quick tests continue")

        page.locator('[data-experiment="weighted"] [data-wb-action="stage-skip"][data-phase="cv"]').click()
        page.wait_for_function("!window.WorkbenchStudio.getState().busy")
        assert fixture["run"]["controls"]["stages"]["weighted"]["cv"] == "skip"
        page.locator('[data-experiment="weighted"] [data-wb-action="queue-cv"]').click()
        page.wait_for_function("!window.WorkbenchStudio.getState().busy")
        assert fixture["run"]["controls"]["stages"]["weighted"]["cv_requested"]
        page.locator("#wb-auto-cv-live").uncheck()
        page.wait_for_function("!window.WorkbenchStudio.getState().busy")
        assert fixture["run"]["controls"]["auto_cv"] is False
        page.locator('[data-experiment="context"] [data-wb-action="move-up"]').click()
        page.wait_for_function("!window.WorkbenchStudio.getState().busy")
        assert fixture["run"]["controls"]["order"][0] == "context"
        passed("Phase-specific skip, explicit CV, automatic-CV toggle and order controls reach the correct run")

        page.locator('[data-wb-editor="motion"] summary').click()
        page.locator('[data-wb-note="motion"]').fill("Discuss Running precision with Anna <script>window.pwned=true</script>")
        page.evaluate("window.dispatchEvent(new Event('focus'))")
        assert "Discuss Running" in page.locator('[data-wb-note="motion"]').input_value()
        page.locator('[data-wb-decision="motion"]').select_option("inconclusive")
        page.locator('[data-wb-editor="motion"] [data-wb-action="save-decision"]').click()
        page.wait_for_function("!window.WorkbenchStudio.getState().busy")
        assert fixture["run"]["controls"]["stages"]["motion"]["decision"] == "inconclusive"
        assert "<script>" in fixture["run"]["controls"]["stages"]["motion"]["note"]
        assert not page.evaluate("Boolean(window.pwned)")
        passed("Review notes survive polling, save with the scientific interpretation and render as inert text")

        page.locator('#wb-legacy-select').select_option(LEGACY)
        page.wait_for_function("!window.WorkbenchStudio.getState().busy")
        page.locator('[data-wb-action="legacy-report"]').first.click()
        assert f"/api/runs/{LEGACY}/view/stages/" in page.locator('#wb-report-frame').get_attribute('src')
        page.locator('[data-wb-action="legacy-pause"]').click()
        page.wait_for_function("!window.WorkbenchStudio.getState().busy")
        assert legacy["status"] == "pausing"
        page.locator('#wb-dataset').select_option(DATA)
        page.locator('.wb-legacy-stage [data-wb-action="rerun"]').click()
        page.wait_for_function("!window.WorkbenchStudio.getState().busy")
        rerun = [r for r in requests if r['path'] == '/api/workbench/start'][-1]['body']
        assert rerun['experiment_ids'] == ['no-magnetometer'] and rerun['dataset_id'] == DATA and rerun['fresh_run']
        passed("Earlier stage reports stay readable; pause and rerun use the original run and selected new dataset respectively")

        fixture['preparation'] = None
        page.evaluate("window.dispatchEvent(new Event('focus'))")
        page.locator('#wb-dataset').select_option(OLD_DATA)
        assert page.locator('#wb-start').is_disabled()
        assert page.locator('#wb-choose-context').is_disabled()
        page.locator('[data-wb-action="filter"][data-filter="reviewer"]').click()
        assert page.locator('#wb-experiment-list .wb-experiment').count() == 6
        assert page.locator('#wb-choose-window-2s').is_enabled()
        assert not page.evaluate('Boolean(window.pwned)')
        passed("Old datasets expose compatible reviewer tests and block unsupported continuous hypotheses")

        page.locator('#wb-dataset').select_option(DATA)
        page.locator('[data-wb-action="filter"][data-filter="hypothesis"]').click()
        fixture['run']['result']['stages'][0]['cv'].update(status='running',completed_folds=2,partial_report_html='cv/local/partial/index.html',partial_result={'summary':{'outer_folds':2},'folds':[{},{}]})
        page.evaluate("window.dispatchEvent(new Event('focus'))")
        page.wait_for_selector('[data-experiment="local"] [data-wb-action="report"][data-phase="cv"]')
        page.locator('[data-experiment="local"] [data-wb-action="report"][data-phase="cv"]').click()
        assert 'cv/local/partial/index.html' in page.locator('#wb-report-frame').get_attribute('src')
        passed('Partial CV has its own page and saved-fold count without borrowing quick predictions')

        page.locator('[data-wb-action="filter"][data-filter="optional"]').click()
        fixture['start_error']='<script>window.pwned=true</script> Source changed; import again.'
        page.locator('[data-experiment="raw-motion"] [data-wb-action="rerun"]').click()
        page.wait_for_function('!window.WorkbenchStudio.getState().busy')
        assert 'Source changed' in page.locator('#wb-error').inner_text()
        assert not page.evaluate('Boolean(window.pwned)')
        assert page.locator('#wb-notice').is_hidden()
        passed('Backend rejection remains a visible escaped error without false success')

        page.set_viewport_size({'width':390,'height':844})
        page.screenshot(path=str(Path(tempfile.gettempdir())/'czu-workbench-mobile.png'), full_page=True)
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth + 1')
        page.set_viewport_size({'width':1440,'height':1000})
        page.locator('#workbench').scroll_into_view_if_needed()
        page.screenshot(path=str(Path(tempfile.gettempdir())/'czu-workbench-desktop.png'), full_page=True)
        assert not errors, errors
        passed('Desktop and mobile rendering has no horizontal overflow or client-side exceptions')

        # Reproduce the reported seven-fold failure. Recovery must never start while the queue is active.
        previous = run_fixture()
        previous.update(compatibility={"compatible": False, "reason": "Earlier numerical code."},
                        recoverable_cv=["local"])
        previous["result"]["stages"][0]["cv"].update(status="failed", completed_folds=7,
            error="ValueError: Numerical phase finished without its required auditable artifacts.")
        fixture.update(run=previous, preparation=None, start_error=None)
        page.reload()
        recovery = page.locator('[data-experiment="local"] [data-wb-action="recover-cv"]')
        recovery.wait_for()
        assert recovery.is_disabled()
        assert page.locator('#wb-auto-cv-live').is_disabled()
        assert not page.locator('[data-experiment="local"] [data-wb-action="stage-skip"]').count()
        previous["status"] = "paused"
        page.evaluate("window.dispatchEvent(new Event('focus'))")
        page.locator('[data-wb-action="recover-cv"]:enabled').wait_for()
        pos = len(requests)
        await_action = page.locator('[data-wb-action="show-problem"]')
        await_action.click()
        recovery.click()
        page.wait_for_function("!window.WorkbenchStudio.getState().busy")
        posted = [r for r in requests[pos:] if r["method"] == "POST"]
        assert [r["path"] for r in posted] == [f"/api/runs/{RUN}/workbench-recover"]
        assert posted[0]["body"] == {"stage_id":"local"}
        assert page.locator('[data-experiment="local"] [data-wb-action="report"][data-phase="cv"]').is_visible()
        passed("A paused historical run can recover one completed numerical phase without restarting fitting")

        # Re-open a live paper run. The report and links must refer to the same run.
        fixture.update(run=paper_fixture(), preparation=None, start_error=None)
        legacy["status"] = "completed"
        page.reload()
        page.wait_for_selector('#wb-paper:not([hidden])')
        assert "4 of 14" in page.locator('#wb-exports-title').inner_text()
        assert "DT5" in page.locator('#wb-holdout-title').inner_text()
        page.locator('#wb-holdout summary').click()
        assert "Required in training" in page.locator('#wb-holdout-detail').inner_text()
        page.locator('#wb-choices summary').click()
        assert "Selected with mean gain" in page.locator('#wb-choice-detail').inner_text()
        assert "Mean gain below" in page.locator('#wb-choice-detail').inner_text()
        page.locator('#wb-bundles summary').click()
        for key in ("motion", "motion-6"):
            url = f"/api/runs/{RUN}/files/cv/{key}/inference_bundle.zip"
            assert page.locator(f'#wb-bundles-list a[href="{url}"]').count() == 1
            assert "0.680" in page.locator(f'[data-experiment="{key}"]').inner_text()
        for ext in ("csv", "json"):
            url = f"/api/runs/{RUN}/files/paper/comparisons.{ext}"
            assert page.locator(f'#wb-export-links a[href="{url}"]').count() == 1
        assert f"/api/runs/{RUN}/view/paper/index.html" in page.locator("#wb-report-frame").get_attribute("src")
        page.locator('#wb-overview').click()
        assert "/view/workbench/index.html" in page.locator("#wb-report-frame").get_attribute("src")
        page.locator('#wb-paper').click()
        assert "/view/paper/index.html" in page.locator("#wb-report-frame").get_attribute("src")
        passed("Paper table, paired downloads, rankings and verified model bundles all use the selected run")
        page.locator('#wb-task').select_option("6")
        assert page.locator('.wb-experiment').count() == 9
        assert page.locator('[data-experiment="motion"]').count() == 0
        assert "Screen only" in page.locator('[data-experiment="gait-6"]').inner_text()
        page.locator('[data-experiment="gait-6"] [data-wb-action="queue-cv"]').click()
        page.wait_for_function('!window.WorkbenchStudio.getState().busy')
        assert fixture['run']['controls']['stages']['gait-6']['cv_requested']
        assert not fixture['run']['controls']['stages']['gait']['cv_requested']
        page.locator('[data-wb-action="clear-selection"]').click()
        page.locator('[data-wb-action="select-visible"]').click()
        assert page.locator('#wb-selection-count').inner_text().startswith('9 ')
        passed("Task filtering, manual CV and visible selection keep the other label task unchanged")
        for width in (320, 390, 690, 940, 1320):
            page.set_viewport_size({"width": width, "height": 840})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"), width
        assert not errors, errors
        passed("Open ranking, selection and model panels fit phone through desktop widths")
        page.locator('#wb-auto-cv-new').uncheck()
        page.locator('#wb-smart-cv').uncheck()
        page.locator('#wb-start-selected').click()
        page.wait_for_function('!window.WorkbenchStudio.getState().busy')
        request = [r for r in requests if r['path']=='/api/workbench/start'][-1]['body']
        assert request['experiment_ids'] == [key for key in PAPER if key.endswith('-6')]
        assert not request['smart_cv'] and not request['auto_cv']
        passed("Custom runs can limit work to the six-class screen without queuing tuning")

        mismatch = browser.new_page()
        mismatch.route('**/*',handler)
        mismatch.goto('http://127.0.0.1:9876/overnight.html?studio_instance=wrong-instance')
        mismatch.wait_for_function('window.WorkbenchStudio && !window.WorkbenchStudio.getState().busy')
        assert not mismatch.evaluate('window.WorkbenchStudio.getState().ready')
        assert mismatch.locator('#wb-start').is_disabled()
        assert 'another Studio instance' in mismatch.locator('#wb-error').inner_text()
        passed('Launcher-instance mismatch blocks workbench mutations until the correct local URL is opened')
        browser.close()
    print(json.dumps({'passed':len(checks),'checks':checks},indent=2))


if __name__ == '__main__':
    main()
