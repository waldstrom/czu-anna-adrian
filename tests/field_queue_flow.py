"""Browser acceptance for the real worker queue. Set STUDIO_QUEUE_FILES=32 for a longer run."""
import os
import time
from zipfile import ZipFile

from field_browser_flow import recording, run_browser


def check_queue(page, url):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("response", lambda r: errors.append(r.url) if r.status >= 400 else None)
    page.set_default_timeout(30000)
    page.goto(url.split("#")[0] + "#inference", wait_until="networkidle")
    locate = page.locator
    size = max(3, int(os.environ.get("STUDIO_QUEUE_FILES", 4)))

    def wait(condition, seconds=40):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if locate("#alert").is_visible():
                raise AssertionError(locate("#alert").text_content())
            assert not errors, errors
            if page.evaluate(condition):
                return
            page.wait_for_timeout(150)
        raise AssertionError((condition, locate("#step-content").inner_text()[:1500]))

    def action(name):
        locate(f'[data-queue-action="{name}"]').click()

    # Keep one recording outside the chosen day. A different file has two
    # half-second segments on that day, neither long enough to classify.
    inputs = [recording(i, "100ms", 150) for i in range(size)]
    short = inputs[1]["buffer"].splitlines(keepends=True)
    inputs[1]["buffer"] = b"".join(short[:6] + short[-5:])
    outside = recording(size, "100ms", 150)
    outside["buffer"] = outside["buffer"].replace(b"2025-01-01", b"2025-01-02")
    locate('[data-action="upload"]').click()
    locate("#upload").set_input_files(inputs + [outside])
    locate("#slice-month").wait_for()
    locate("#slice-stream").click()
    wait(f"!state.importing && state.ranges.length === {size+1}", 120)
    days = locate(".nav-month button:enabled")
    days.first.wait_for()
    assert days.count() == 2
    review = locate('[data-queue-action="review"]')
    locate("#range-start").fill("2025-01-02T00:00:30")
    assert review.is_disabled()
    days.last.click()
    assert "1 file" in review.inner_text()
    action("review")
    locate("#queue-dates").click()
    days.first.click()
    assert review.count() == 1 and f"{size} files" in review.inner_text()
    desktop = page.viewport_size
    for width in (1100, 870, 390):
        page.set_viewport_size({"width": width, "height": 860})
        assert locate(".picker").evaluate("el => el.scrollWidth <= el.clientWidth")
    action("review")
    assert locate("#modal").evaluate("el => el.scrollWidth <= el.clientWidth")
    page.set_viewport_size(desktop)
    assert locate(".queue-files input:checked").count() == size
    assert locate(".queue-files input:disabled").count() == 1
    assert outside["name"] in locate(".queue-files label:has(input:disabled)").inner_text()
    locate("#queue-all").uncheck()
    assert locate("#queue-start").is_disabled()
    locate("#queue-all").check()
    assert locate(".queue-files input:checked").count() == size
    assert not locate(".queue-files input:disabled").is_checked()
    locate("#queue-start").click()
    wait("currentBatch()?.items.some(i => i.status === 'running')")
    assert locate('#queue-panel[data-active="true"]').is_visible() and review.is_hidden()
    action("pause")
    wait("currentBatch()?.status === 'paused'")
    checkpoint = page.evaluate("currentBatch().items[0].job")
    assert checkpoint and page.evaluate("currentBatch().items[0].status") == "completed"
    assert locate('.picker [data-action="run"]').is_disabled()
    page.reload(wait_until="networkidle")
    wait("currentBatch()?.status === 'paused' && !state.active")
    print(f"PASS {size} files, paused after first and restored after reload", flush=True)

    action("resume")
    wait("currentBatch()?.status === 'running'")
    page.reload(wait_until="networkidle")
    wait("!queueBusy() && batchList()[0]?.status === 'failed'", 30 * size)
    items = page.evaluate("batchList()[0].items")
    assert outside["name"] not in {i["name"] for i in items}
    assert items[0]["job"] == checkpoint and items[0]["attempts"] == 1
    assert items[1]["status"] == "failed" and items[1]["error"]
    completed = [i["job"] for i in items if i["status"] == "completed"]
    assert len(set(completed)) == size - 1 and len(items) == size
    assert locate("#inference-run option").count() == size
    for kind, count in [("ddmt", size-1), ("csv", (size-1)*3)]:
        with page.expect_download() as download:
            locate(f'.queue-exports [href$="/{kind}"]').click()
        with ZipFile(download.value.path()) as archive:
            assert len(archive.namelist()) == count + 1
            assert "manifest.json" in archive.namelist()
            assert archive.testzip() is None
    # Completion after a reload must restore imports, while a new selection
    # must not inherit the completed batch's controls or download links.
    locate('[data-action="upload"]').click()
    locate("#upload").set_input_files(recording(size+1, "100ms", 100))
    locate('[data-action="import"]').click()
    wait("!state.importing && state.ranges.length === 1")
    assert locate("#queue-panel").is_hidden()
    assert locate("#inference-run option").count() == size
    locate('aside a[href="#history"]').click()
    locate(".queue-errors input").check()
    assert locate(".queue-items li:visible").count() == 1
    locate(".queue-errors input").uncheck()
    action("retry")
    wait("batchList()[0]?.items[1].attempts === 2 && !queueBusy()")
    assert page.evaluate("batchList()[0].items.filter(i=>i.status==='completed').map(i=>i.job)") == completed
    action("open-" + checkpoint)
    locate(".run-downloads").wait_for()
    assert page.evaluate("state.view.result.windows") == 15
    assert not errors, errors
    print(f"PASS {size-1} independent jobs, failure isolated, retry preserved results, downloads reopened")


if __name__ == "__main__":
    run_browser(check_queue)
