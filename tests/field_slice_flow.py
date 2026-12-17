"""Exercise the local-file worker and actual imports. Set STUDIO_LARGE_SLICE=1 for 2.59 GB."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading

from playwright.sync_api import sync_playwright


def check_file_slice(page, workspace):
    page.set_default_timeout(15000)
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.locator('nav a[href="#inference"]').click()

    def choose(file, rate=None):
        page.locator('[data-action="upload"]').first.click()
        page.locator("#upload").set_input_files(file)
        if rate:
            page.locator("#rate").fill(str(rate))
        page.locator("#index-file").click()

    def select(start, stop):
        page.locator("#slice-start").fill(start)
        page.locator("#slice-stop").fill(stop)
        page.locator("#slice-import:enabled").wait_for()

    def transfer():
        with page.expect_response(lambda r: "/api/field/sources?" in r.url and r.request.method == "POST") as response:
            page.locator("#slice-import").click()
        assert response.value.ok, response.value.text()
        data = response.value.json()
        page.locator("body:not(.busy)").wait_for()
        assert not errors, errors
        return data

    sample = Path(__file__).resolve().parents[1] / "example_data/revision-dataset/032_DT1_3.txt"
    choose(sample)
    assert page.locator("#slice-start").input_value() == "2019-03-14T14:35:03.3"
    select("2019-03-14T15:30:00.111", "2019-03-14T15:30:30.111")
    part = transfer()
    lines = sample.read_bytes().splitlines(keepends=True)
    keep = [i for i, line in enumerate(lines[1:]) if b"15:30:00.111" <= line.split(b"\t")[8] < b"15:30:30.111"]
    expected = lines[0] + b"".join(lines[i + 1] for i in keep)
    assert part["source_start"] == keep[0] and part["source_stop"] == keep[-1] + 1
    assert part["file_slice"]["transferred_bytes"] == len(expected)
    assert part["original_bytes"] == sample.stat().st_size and len(expected) < sample.stat().st_size / 100
    assert (Path(workspace) / "field/sources" / part["id"] / "upload.txt").read_bytes() == expected
    print("PASS exact native DDMT byte range from a late block", flush=True)

    # Embedded separator, UTF-8 multibyte animal IDs, explicit offsets and no final newline.
    text = 'animal_id,Timestamp,Acc_x,Acc_y,Acc_z\r\n' + '\r\n'.join(
        f'"Hirsch, Č",{stamp},1,0,1' for stamp in
        [f"2026-01-01T02:00:{sec:02d}.{n}00001000+02:00" for sec in (0, 1, 2, 40, 41) for n in range(10)])
    choose({"name": "collar.csv", "mimeType": "text/csv", "buffer": text.encode()})
    select("2026-01-01T00:00:01.1", "2026-01-01T00:00:41.9")
    part = transfer()
    assert part["source_start"] == 11 and part["source_rows"] == 38 and part["sessions"] == 2
    assert part["animals"] == ["Hirsch, Č"]
    print("PASS offsets, nanoseconds, gaps, UTF-8 and quoted separators", flush=True)

    clock = b"Date;Time;ax;ay;az\n" + b"".join(
        (stamp + b";1,5;0;0\n") * 10 for stamp in
        [b"29/02/2024;23:59:58", b"29/02/2024;23:59:59", b"01/03/2024;00:00:00",
         b"01/03/2024;00:00:01", b"01/03/2024;00:00:02"])
    choose({"name": "whole.csv", "mimeType": "text/csv", "buffer": clock})
    assert page.locator("#slice-start").get_attribute("step") == "1"
    select("2024-02-29T23:59:59", "2024-03-01T00:00:02")
    part = transfer()
    assert part["source_start"] == 10 and part["source_rows"] == 30
    assert part["end"].startswith("2024-03-01T00:00:01.9")
    print("PASS complete reconstructed seconds across midnight", flush=True)

    header = b"timestamp,acc_x,acc_y,acc_z\n"
    bad = header + b"2025-02-01T00:00:01,1,2,3\n2025-02-01T00:00:00,1,2,3"
    choose({"name": "reset.csv", "mimeType": "text/csv", "buffer": bad})
    assert "backwards" in page.locator("#modal .error:visible").inner_text()
    assert page.locator('#modal [data-action="import"]').is_enabled()
    page.keyboard.press("Escape")
    choose({"name": "clock.col", "mimeType": "text/plain", "buffer": b"1\t0\t0\n" * 400}, rate=10)
    select("1970-01-01T00:00:05", "1970-01-01T00:00:15")
    page.locator("#rate").fill("20")
    assert page.locator("#slice-import").count() == 0
    page.locator("#index-file").click()
    select("1970-01-01T00:00:05", "1970-01-01T00:00:15")
    part = transfer()
    assert part["source_start"] == 100 and part["source_rows"] == 200
    assert part["start"].startswith("1970-01-01T00:00:05")
    print("PASS reset guard, cancelling stale indexes and clockless slices", flush=True)

    if os.environ.get("STUDIO_LARGE_SLICE"):
        page.locator('[data-action="upload"]').first.click()
        # One shared Blob repeated by reference. The worker reads every byte.
        page.evaluate("""() => {
            const block = new Blob(["1.000000\\t0.123456\\t0.987654\\n".repeat(100000)]);
            const dt = new DataTransfer();
            dt.items.add(new File(Array(960).fill(block), "long.col"));
            const upload = document.getElementById("upload");
            upload.files = dt.files;
            upload.dispatchEvent(new Event("change"));
        }""")
        page.locator("#rate").fill("10")
        page.locator("#index-file").click()
        page.locator("#slice-start").wait_for(timeout=180000)
        select("1970-04-10T00:00", "1970-04-10T00:00:30")
        part = transfer()
        assert part["source_start"] == 85536000 and part["source_rows"] == 300
        assert part["file_slice"]["transferred_bytes"] == 8100
        assert part["original_bytes"] == 2592000000
        print("PASS 96,000,000 local measurements, 2,666 h, 8,100 bytes transferred", flush=True)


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
            page = browser.new_page()
            page.goto(match.group(1), wait_until="networkidle")
            check_file_slice(page, workspace)
            browser.close()
        finally:
            service.terminate()
            service.wait(timeout=15)
