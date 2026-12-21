"""Exercise the time explorer, model inputs, downloads and saved choices in Chromium."""
import csv

from field_browser_flow import run_browser


def check_timeline(page, url):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("response", lambda r: errors.append(r.url) if r.status >= 400 else None)
    page.set_default_timeout(30000)
    page.goto(url.split("#")[0] + "#inference", wait_until="networkidle")
    locate = page.locator

    def nav(action):
        locate(f'[data-navigate="{action}"]').click()

    def ready():
        locate('#time-panel:not([aria-busy]) .nav-detail').wait_for()
        assert not locate("#alert").is_visible(), locate("#alert").text_content()
        assert not errors, errors

    assert locate("#vedba-source").input_value() == "calculated"
    locate(".mapping-audit summary").click()
    assert "vedba" in locate(".mapping-use").locator("..").inner_text()
    assert "vedba_ddmt" not in locate(".mapping-use").locator("..").inner_text()
    locate("[data-action=prepare-time]").click()
    ready()
    assert page.evaluate("state.navigator.report.samples") == 46748
    before = page.evaluate("state.navigator.report.bins[0][2]")
    locate("#vedba-source").select_option("ddmt")
    ready()
    assert page.evaluate("state.navigator.report.bins[0][2]") != before
    locate(".mapping-audit summary").click()
    assert "vedba_ddmt" in locate(".mapping-use").locator("..").inner_text()

    assert locate(".nav-month").is_visible()
    assert "1 of 1 file" in locate(".nav-matches").inner_text()
    locate(".nav-month button:enabled").first.click()
    assert page.evaluate("state.interval.start === state.navigator.lo")
    nav("rows")
    locate(".nav-day").first.wait_for()
    locate("#nav-metric").select_option("peak")
    nav("curve")
    locate(".nav-curve").wait_for()
    nav("in")
    ready()
    assert page.evaluate("state.navigator.b-state.navigator.a < 2400000")
    brush = locate(".nav-curve .nav-brush")
    brush.scroll_into_view_if_needed()
    box = brush.bounding_box()
    page.mouse.move(box["x"] + .27 * box["width"], box["y"] + 30)
    page.mouse.down()
    page.mouse.move(box["x"] + .35 * box["width"], box["y"] + 30, steps=4)
    page.mouse.up()
    assert page.evaluate("100000 < state.interval.stop - state.interval.start && state.interval.stop-state.interval.start < 300000")
    nav("zoom")
    ready()
    assert page.evaluate("state.navigator.step") == 1000
    assert page.evaluate("(state.navigator.start-state.navigator.left) % 1000") == 0
    nav("all")
    assert page.evaluate("state.interval === null")

    def set_stop(offset):
        locate("#range-stop").evaluate(
            """(el, ms) => {el.valueAsNumber = state.navigator.lo + ms;
                el.dispatchEvent(new Event('input', {bubbles:true}))}""", offset)

    set_stop(0)
    assert locate('.picker [data-action="run"]').is_disabled()
    assert not locate('[data-navigate="run"]').count()
    set_stop(30000)
    chosen = page.evaluate("state.interval")
    locate('.picker [data-action="run"]').click()
    locate(".run-downloads").wait_for()
    ready()
    run = locate("#inference-run").input_value()
    assert run and page.evaluate("state.view.result.windows") == 30
    assert page.evaluate("state.view.result.vedba_source") == "ddmt"
    assert page.evaluate("state.navigator.report.windows") == 30
    assert page.evaluate("state.navigator.report.bins.length") == 30
    locate("#nav-metric").select_option("confidence")
    with page.expect_download() as destination:
        nav("csv")
    with destination.value.path().open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert sum(int(row["predicted_seconds"]) for row in rows) == 30
    assert all(row["run"] == run and row["vedba_source"] == "ddmt" for row in rows)
    set_stop(12000)
    nav("inspect")
    locate("#use-visible").wait_for()
    assert page.evaluate("state.explorer.width") == 12
    locate("#use-visible").click()
    assert page.evaluate("state.interval.stop - state.interval.start") == 12000
    locate("#nav-layer").select_option("input")
    ready()
    assert page.evaluate("state.navigator.report.samples") == 46748
    page.reload(wait_until="networkidle")
    locate("#inference-run").select_option(run)
    locate(".run-downloads").wait_for()
    ready()
    assert locate("#vedba-source").input_value() == "ddmt"
    assert page.evaluate("state.interval") == chosen
    assert page.evaluate("state.ranges[0].last") == 46748
    locate('[data-action="ranges"]').click()
    locate('[data-action="apply-ranges"]').click()
    locate("#modal").wait_for(state="hidden")
    assert page.evaluate("state.interval") == chosen
    assert locate("#inference-run").input_value() == run
    page.set_viewport_size({"width": 390, "height": 820})
    for mode in ["calendar", "rows", "curve"]:
        nav(mode)
        ready()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1")
    locate('[data-action="ranges"]').click()
    locate('[data-key="first"]').fill("46401")
    locate('[data-action="apply-ranges"]').click()
    locate('#time-panel:not([aria-busy]) .nav-detail[data-initial*="348 samples"]').wait_for()
    assert page.evaluate("state.navigator.report.samples") == 348
    ready()
    assert page.evaluate("state.navigator.hi-state.navigator.lo < 40000")
    assert not errors, errors
    print("PASS source mapping, signal choice, views, brush, time-limited inference, CSV and replay")


if __name__ == "__main__":
    run_browser(check_timeline)
