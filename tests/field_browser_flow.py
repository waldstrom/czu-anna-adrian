"""Browser acceptance. Run with Playwright and local Chrome in the Studio environment."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading

import numpy as np
import pandas as pd
from playwright.sync_api import sync_playwright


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

    def check_complete():
        wait_for('!document.body.classList.contains("busy")')
        assert not page.locator("#alert").is_visible(), page.locator("#alert").text_content()
        assert not errors, errors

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
    print("PASS example inference across reload, 287 exported bouts", flush=True)

    # A fresh tab has the sample only as an illustration, outside the user's training set.
    page.reload(wait_until="networkidle")
    navigate("training")
    click("upload")
    page.locator("#upload").set_input_files([recording(1, "96ms", 800), recording(2, "50ms", 1600)])
    click("import")
    page.locator(".assignment").nth(1).wait_for()
    check_complete()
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
    assert page.locator("tbody").last.locator("tr").count() == 3
    print("PASS native and resampled multi-import, three animal holdouts, local PR curves", flush=True)
    navigate("training")
    page.locator("#mode").select_option("finetune")
    click("run")
    wait_for("state.active != null")
    check_complete()
    click("use-model")
    page.locator(".gear").wait_for()
    assert page.locator("#model").input_value() == page.evaluate("state.job.id")
    click("run")
    wait_for("state.active != null")
    check_complete()
    page.locator("#bouts").wait_for()
    assert page.evaluate("state.view.result.bout_count") >= 3
    page.locator("#session").select_option("2")
    wait_for("state.view.segment?.trace.id === 'C'")
    assert page.locator(".timeline").inner_text().startswith("Activity timeline")
    print("PASS continuation and local model inference", flush=True)

    navigate("paper")
    page.locator(".paper-chart").wait_for()
    wait_for('document.querySelector(".paper-chart").naturalWidth > 0')
    click("eval-motion-6")
    for option in page.locator("#evaluate optgroup").first.locator("option").all():
        page.locator("#evaluate").select_option(option.get_attribute("value"))
        assert page.locator(".pr polyline").count() in (6, 7)
    page.set_viewport_size({"width": 390, "height": 844})
    for key in ["paper", "inference", "training", "evaluation", "history", "setup"]:
        page.evaluate("k=>location.hash=k", key)
        wait_for("k=>state.page===k", arg=key)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1"), key
    click("probe")
    wait_for("state.hardware?.cuda_ready != null")
    assert page.evaluate("state.hardware.benchmark_ms.cpu") > 0
    check_complete()
    print("PASS 20 model views, paper figure, mobile layout and hardware probe", flush=True)


if __name__ == "__main__":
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
            test_flow(browser.new_page(), match.group(1))
            browser.close()
        finally:
            service.terminate()
            service.wait(timeout=15)
