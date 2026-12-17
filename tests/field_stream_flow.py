"""End-to-end check of calendar-first import and block inference for a large DDMT file."""
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from field_browser_flow import run_browser


def large_ddmt(path):
    # Two deployments separated by two empty months. Enough rows for multiple
    # deferred parts and the real browser threshold, no service patches.
    with path.open("w", encoding="ascii", newline="") as out:
        out.write("Category,Bookmark number,Acc_x,Acc_y,Acc_z,Mag_x,Mag_y,Mag_z,Date,Time hh:mm:ss,"
                  "Acc_x sm,Acc_y sm,Acc_z sm,VeDBA,Mag X smoothed,Mag Y smoothed,Mag Z smoothed,"
                  "VeDBA smoothed,\n")
        for month in (1, 4):
            start = datetime(2023, month, 15)
            for i in range(12_000):
                stamp = (start + timedelta(seconds=i)).strftime("%d/%m/%Y,%H:%M:%S")
                row = (f"Category A,1,0.198242,-0.9104,-0.244385,-1.04541,0.956543,0.753662,{stamp},"
                       "0.199219,-0.90625,-0.244141,0.00390625,-1.04883,0.960449,0.760742,0.00708008,\n")
                out.write(row * 10)


def check_stream(page, url):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("response", lambda r: errors.append(r.url) if r.status >= 400 else None)
    page.set_default_timeout(60_000)
    page.goto(url.split("#")[0] + "#inference", wait_until="networkidle")
    q = page.locator
    q("[data-action=upload]").click()
    with TemporaryDirectory() as folder:
        path = Path(folder) / "logger.csv"
        large_ddmt(path)
        assert path.stat().st_size > 32 * 1024**2
        q("#upload").set_input_files(path)
        with page.expect_response(lambda r: "/field/sources?" in r.url) as uploaded:
            q("#slice-stream").click()
        assert "stream=true" in uploaded.value.url
        assert uploaded.value.ok
    q(".nav-month").wait_for()
    assert page.evaluate("sources().length === 2 && sources().every(s => s.deferred)")
    assert q("#nav-month").input_value() == "2023-01"
    assert not q('#nav-metric option[value="mean"]').count()
    q(".nav-month button:enabled").click()
    q("[data-navigate=next]").click()
    assert q("#nav-month").input_value() == "2023-04"
    q(".nav-month button:enabled").click(modifiers=["Shift"])
    assert "2 recorded days" in q(".nav-matches").inner_text()

    q("#range-start").fill("2023-02-01T00:00")
    q("#range-stop").fill("2023-02-02T00:00")
    assert q("[data-action=run]").is_disabled()
    assert "No recording" in q(".nav-selection").inner_text()
    q("[data-navigate=all]").click()
    q("[data-navigate=rows]").click()
    q(".nav-day button:enabled").first.wait_for()
    assert q("#nav-metric").input_value() == "samples"
    q("[data-navigate=curve]").click()
    q(".nav-curve").wait_for()
    q("#vedba-source").select_option("ddmt")
    q(".nav-month").wait_for()
    q("[data-navigate=preview]").click()
    q(".nav-curve").wait_for()
    assert q("#nav-metric").input_value() == "mean"
    assert page.evaluate("state.navigator.report.samples") == 9000
    assert abs(page.evaluate("state.navigator.report.bins[0][2]") - 0.00390625) < 1e-6
    q("[data-navigate=model]").click()
    q("[data-action=run]").click()
    q(".inference-stage").wait_for()
    q(".run-downloads").wait_for(timeout=120_000)
    assert page.evaluate("state.view.result.windows") == 24_000
    assert page.evaluate("state.view.result.vedba_source") == "ddmt"
    key = q("#inference-run").input_value()
    page.reload(wait_until="networkidle")
    q("#inference-run").select_option(key)
    q(".run-downloads").wait_for()
    q("#nav-layer").select_option("input")
    q(".nav-month").wait_for()
    assert page.evaluate("state.view.result.windows") == 24_000
    assert not errors, errors
    print("PASS deferred upload, sparse months, gaps, live progress, 24,000 windows and history")


if __name__ == "__main__":
    run_browser(check_stream)
