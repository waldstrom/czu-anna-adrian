"""Exercise the Setup benchmark against the real local service in Chromium."""
import json
from urllib.parse import urlsplit

from field_browser_flow import run_browser


def check_benchmark(page, url):
    errors, starts = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("response", lambda response: errors.append(response.url) if response.status >= 400 else None)

    def track_start(request):
        if request.method == "POST" and urlsplit(request.url).path == "/api/field/benchmark":
            starts.append(request.url)

    page.on("request", track_start)
    page.set_default_timeout(30000)
    page.goto(url.split("#")[0] + "#setup", wait_until="networkidle")
    locate = page.locator
    panel = locate("#benchmark-panel")
    start = locate("[data-action=probe]")

    def narrow_layout():
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")

    locate("#benchmark-panel[data-status=idle]").wait_for()
    assert not starts
    start.click()
    locate("#benchmark-panel[data-status=running] #stop-benchmark").wait_for()
    # Reload while the suite is active. The new page should attach to the
    # existing worker without starting a second fit.
    page.reload(wait_until="domcontentloaded")
    locate("#benchmark-panel[data-status=running] #stop-benchmark").wait_for()
    narrow_layout()
    locate("#benchmark-panel:is([data-status=completed],[data-status=failed],[data-status=cancelled])").wait_for(
        timeout=330000)
    assert panel.get_attribute("data-status") == "completed", panel.inner_text()
    assert len(starts) == 1
    narrow_layout()
    with page.expect_download() as download:
        locate("#download-benchmark").click()
    assert download.value.suggested_filename.endswith(".json")
    report = json.loads(download.value.path().read_text(encoding="utf-8"))
    assert report["status"] == "completed"
    method = locate(".bench-method").text_content()
    assert ("temporary copy" in method) == report["workload"]["source_normalized"]
    cpu = {row["id"]: row for row in report["tests"] if row["device"] == "cpu"}
    for stage in ("prepare", "features", "inference", "pipeline", "fit"):
        row = cpu[stage]
        assert row["status"] == "completed" and row["ms"] > 0 and row["per_second"] > 0
        displayed = locate(f"[data-stage={stage}][data-device=cpu]")
        assert displayed.is_visible(), stage
        cells = displayed.locator("td").all_inner_texts()
        assert cells[1] == page.evaluate("ms => elapsedBenchmark(ms)", row["ms"])
        assert cells[2] == page.evaluate("t => fmt(t.per_second) + ' ' + t.unit + '/s'", row)
    assert cpu["fit"]["count"] >= 80000 and report["workload"]["rounds"] >= 200
    assert page.evaluate("state.hardware.benchmark_ms.cpu") == cpu["fit"]["ms"]
    assert not page.evaluate("state.history.jobs.length")

    hours, estimate = locate("#benchmark-hours"), locate("#benchmark-estimate")
    hours.fill("24")
    short = estimate.inner_text()
    hours.fill("1000")
    assert short and short != estimate.inner_text() and len(starts) == 1
    narrow_layout()
    page.set_viewport_size({"width": 1280, "height": 850})
    page.reload(wait_until="domcontentloaded")
    locate("#benchmark-panel[data-status=completed]").wait_for()
    assert len(starts) == 1 and start.is_enabled()
    start.click()
    locate("#stop-benchmark").click()
    locate("#benchmark-panel[data-status=cancelled]").wait_for()
    assert len(starts) == 2 and start.is_enabled()
    assert not locate("#alert").is_visible(), locate("#alert").text_content()

    # Simulate a verified launcher on a CPU-only test host. Early exits can
    # return an inventory before either CUDA stage has had a chance to run.
    verified = dict(report["hardware"], gpus=["Test GPU"], profile="cuda", cuda_ready=True)
    page.route("**/api/field/hardware", lambda route: route.fulfill(json=verified))
    page.reload(wait_until="networkidle")
    cuda = locate(".metrics b").filter(has_text="Verified")
    cuda.wait_for()
    for status in ("failed", "cancelled"):
        interrupted = dict(status=status, tests=[], hardware=dict(verified, cuda_ready=None))
        page.route("**/api/field/benchmark", lambda route: route.fulfill(json=interrupted), times=1)
        start.click()
        locate(f"#benchmark-panel[data-status={status}]").wait_for()
        assert cuda.is_visible() and "CUDA ready" in locate("#machine").text_content()
    assert not errors, errors
    print("PASS benchmark reload, CPU stages, estimates, JSON, mobile layout, cancellation and CUDA status")


if __name__ == "__main__":
    run_browser(check_benchmark)
