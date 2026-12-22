"""Exercise the paper comparison against the bundled holdout results."""

import csv
import struct
from collections import defaultdict
from xml.etree import ElementTree


def check_paper_controls(page):
    """Start on the paper overview with its recording selector loaded."""
    grid = page.locator(".paper-comparison")
    rows = grid.locator("tbody tr")
    timeline = page.locator("#paper-model")
    algorithm = page.locator("#paper-algorithm")
    panel = page.locator(".sensor-shap")
    grouping = panel.locator("#importance-group")
    style = panel.locator("#importance-style")

    def sort(key):
        grid.locator(f'[data-action="paper-sort-{key}"]').click()

    def column(index):
        return rows.locator(f"td:nth-child({index})").all_text_contents()

    def scores(index):
        return [float(value.rstrip("%")) for value in column(index)]

    def check_default():
        assert rows.count() == 10 and timeline.locator("option").count() == 20
        assert page.locator("#paper-task").input_value() == "6"
        assert page.locator("#paper-metric").input_value() == "macro_f1"
        assert algorithm.input_value() == "all" and timeline.input_value() == "motion-6"
        assert rows.first.locator('[data-action="paper-model-motion-6"]').get_attribute("aria-pressed") == "true"
        assert grid.locator('th[aria-sort="descending"]').inner_text().startswith("Mean")
        assert "75.07%" in rows.first.inner_text() and "74.63%" in rows.first.inner_text()
        assert grid.locator('[data-study-id="motion-6"]').get_attribute("href") == "#method"

    def download(action, filename):
        with page.expect_download() as export:
            panel.locator(f'[data-action="{action}"]').click()
        assert export.value.suggested_filename == filename
        return export.value.path()

    def check_shares(model, group, n_groups, feature_counts=None, *, windows=False):
        assert panel.get_attribute("data-fit") == model
        grouping.select_option(group)
        if windows:
            style.select_option("windows")
        suffix = "-windows" if windows else ""
        path = download("sensor-csv", f"{model}-{group}-shap{suffix}.csv")
        with path.open(encoding="utf-8-sig", newline="") as csv_file:
            shares = list(csv.DictReader(csv_file))
        classes = {"Foraging", "Resting", "Sleeping", "Vigilance", "Walking"}
        classes.update({"Fast locomotion"} if model.endswith("-6") else {"Running", "Trotting"})
        by_class = defaultdict(dict)
        totals = defaultdict(float)
        for row in shares:
            assert row["model"] == model and row["fit"] == "all_deer"
            assert row["windows"] == "1792" and row["windows_per_deer"] == "256"
            name, label = row[group], row["behaviour"]
            if group == "source":
                name = (name, row["family"], row["window_seconds"])
            assert name and name not in by_class[label]
            by_class[label][name] = int(row["features"])
            percent = float(row["percent"])
            assert 0 <= percent <= 100
            totals[label] += percent
        assert set(by_class) == classes
        counts = by_class["Foraging"]
        assert len(counts) == n_groups and all(groups == counts for groups in by_class.values())
        assert sum(counts.values()) == (107 if "no-mag" in model else 140)
        if feature_counts:
            assert sorted(counts.values()) == sorted(feature_counts)
        assert all(abs(total - 100) < 1e-6 for total in totals.values())
        if windows:
            assert panel.locator(".sensor-plot g title").count() == len(shares)
        if group == "source":
            sources = defaultdict(int)
            for (source, family, seconds), count in counts.items():
                sources[source] += count
                assert source == ("MAG" if "Magnetic" in family else "ACC")
                assert seconds and (not windows or "|" not in seconds)
            assert sources == ({"ACC": 107} if "no-mag" in model else {"ACC": 99, "MAG": 41})
        return shares

    check_default()
    panel.wait_for()
    grid.locator('[data-action="sensor-focus"]').click()
    assert grouping.input_value() == "source" and style.input_value() == "bars"
    grouped = check_shares("motion-6", "source", 14)
    widths = {r["family"]: r["window_seconds"] for r in grouped}
    assert widths["Jerk"] == "1|3|10" and widths["VeDBA context"] == "3|10|30"
    for family in ("VeDBA contrasts", "Acceleration contrasts", "Magnetic contrasts"):
        assert widths[family] == "3-10|3-30"

    desktop = page.viewport_size
    page.set_viewport_size({"width": 390, "height": 844})
    compact = panel.locator(".sensor-compact")
    compact.wait_for()
    assert compact.locator(".source-total").count() == 2
    compact.locator("#importance-class").select_option(label="Walking")
    assert compact.locator("option:checked").inner_text() == "Walking"
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1")
    detailed = check_shares("motion-6", "source", 32, windows=True)
    assert panel.locator(".sensor-plot").is_visible() and not compact.is_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1")
    page.set_viewport_size(desktop)
    for row in grouped:
        parts = [p for p in detailed if p["behaviour"] == row["behaviour"] and p["family"] == row["family"]]
        assert {p["window_seconds"] for p in parts} == set(row["window_seconds"].split("|"))
        assert sum(int(p["features"]) for p in parts) == int(row["features"])
        assert abs(sum(float(p["percent"]) for p in parts) - float(row["percent"])) < 1e-6
    svg = ElementTree.parse(download("sensor-svg", "motion-6-source-shap-windows.svg")).getroot()
    assert svg.tag == "{http://www.w3.org/2000/svg}svg"
    assert len(svg.findall(".//{*}g/{*}title")) == len(detailed)
    check_shares("motion-6", "family", 12, [21, 21, 7, 18, 18, 9, 10, 12, 6, 6, 8, 4])
    assert style.input_value() == "matrix" and not style.locator('option[value="windows"]').count()
    assert panel.locator(".sensor-plot g title").count() == 72
    with download("sensor-png", "motion-6-family-shap-heatmap.png").open("rb") as image:
        assert image.read(8) == b"\x89PNG\r\n\x1a\n"
        image.seek(16)
        width, height = struct.unpack(">II", image.read(8))
        assert width >= 900 and height >= 532
    with download("predictor-csv", "motion-6-predictors.csv").open(encoding="utf-8-sig", newline="") as csv_file:
        predictors = list(csv.DictReader(csv_file))
    assert len(predictors) == len({(r["behaviour"], r["predictor"]) for r in predictors}) == 140 * 6
    assert all(row["family"] == "Cross-scale contrasts" for row in predictors if "_minus_" in row["predictor"])
    by_window = defaultdict(list)
    for row in predictors:
        by_window[row["behaviour"], row["source"], row["source_family"], row["window_seconds"]].append(row)
    for row in detailed:
        members = by_window[row["behaviour"], row["source"], row["family"], row["window_seconds"]]
        assert len(members) == int(row["features"])
        assert abs(sum(float(p["mean_abs_shap"]) for p in members) - float(row["mean_abs_shap_sum"])) < 1e-6
    check_shares("motion-6", "scale", 9, [49, 15, 15, 15, 5, 5, 12, 12, 12])
    check_shares("motion-6", "block", 3, [49, 55, 36])
    check_shares("motion-6", "sensor", 3, [79, 41, 20])
    sort("mean")
    assert scores(10) == sorted(scores(10))
    sort("name")
    names = rows.locator("td:first-child button").all_text_contents()
    assert names[0] == "Local reference" and names[-1] == "Shorter context"
    assert names.index("Motion") < names.index("Multitemporal context") < names.index("Relative posture")
    sort("algorithm")
    assert column(2) == ["RF"] + ["XGB"] * 9
    sort("DT2")
    assert scores(4) == sorted(scores(4), reverse=True)
    sort("pooled")
    page.locator("#paper-metric").select_option("accuracy")
    assert scores(11) == sorted(scores(11), reverse=True)
    assert "77.72%" in rows.first.inner_text()
    algorithm.select_option("random_forest")
    assert panel.count() == 0 and grid.locator('[data-action="sensor-focus"]').count() == 0
    assert rows.count() == 1 and timeline.input_value() == "motion-6-random_forest"
    assert timeline.locator("option").count() == 2
    page.locator("#paper-task").select_option("7")
    assert timeline.input_value() == "motion-random_forest"
    algorithm.select_option("xgboost")
    assert rows.count() == 9 and column(2) == ["XGB"] * 9
    assert timeline.locator("option").count() == 18
    timeline.select_option("motion")
    check_shares("motion", "family", 12)
    check_shares("motion", "source", 32, windows=True)
    page.locator('#record-focus [data-action="eval-motion"]').click()
    assert page.locator("#evaluate").input_value() == "motion"
    assert panel.get_attribute("data-fit") == "motion" and style.input_value() == "windows"
    page.locator("#evaluate").select_option("posture-no-mag-6")
    check_shares("posture-no-mag-6", "source", 28, windows=True)
    style.select_option("bars")
    page.locator('[data-action="study-overview"]').click()
    assert panel.get_attribute("data-fit") == timeline.input_value() == "motion"
    timeline.select_option("posture-no-mag")
    check_shares("posture-no-mag", "source", 12)
    check_shares("posture-no-mag", "family", 11)
    check_shares("posture-no-mag", "scale", 11)
    check_shares("posture-no-mag", "block", 4, [28, 35, 36, 8])
    timeline.select_option("gait-6")
    assert panel.count() == 0
    assert page.locator("#paper-task").input_value() == "6"
    assert grid.locator('[data-action="paper-model-gait-6"]').get_attribute("aria-pressed") == "true"
    assert grid.locator('[data-action="paper-model-motion-6"]').get_attribute("aria-pressed") == "false"
    assert grid.locator(".tag").inner_text() == "Final pick"
    page.locator("#paper-session").select_option("3")
    algorithm.select_option("random_forest")
    page.locator("#paper-task").select_option("7")
    grid.get_by_role("button", name="Back to final pick").click()
    check_default()
    assert panel.get_attribute("data-fit") == "motion-6" and grouping.input_value() == "source"
    assert style.input_value() == "bars"
    assert page.locator("#paper-session").input_value() == "0"
    print("PASS importance for all four fits, CSV and figure exports, mobile layout, filters and reset", flush=True)
