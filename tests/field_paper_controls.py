"""Exercise the paper comparison against the bundled holdout results."""

import csv
from collections import defaultdict


def check_paper_controls(page):
    """Start on the paper overview with its recording selector loaded."""
    grid = page.locator(".paper-comparison")
    rows = grid.locator("tbody tr")
    timeline = page.locator("#paper-model")
    algorithm = page.locator("#paper-algorithm")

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

    check_default()
    panel = page.locator(".sensor-shap")
    panel.wait_for()
    assert panel.get_attribute("data-fit") == "motion-6" and panel.locator("tbody tr").count() == 6
    grid.get_by_role("button", name="Sensor importance").click()
    with page.expect_download() as export:
        panel.locator('[data-action="sensor-csv"]').click()
    assert export.value.suggested_filename == "motion-6-sensor-shap.csv"
    with export.value.path().open(encoding="utf-8-sig") as csv_file:
        shares = list(csv.DictReader(csv_file))
    assert len(shares) == 18
    totals = defaultdict(float)
    for row in shares:
        assert row["model"] == "motion-6" and row["fit"] == "all_deer"
        totals[row["behaviour"]] += float(row["percent"])
    assert len(totals) == 6 and "Fast locomotion" in totals
    assert all(abs(total - 100) < 1e-6 for total in totals.values())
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
    assert panel.count() == 0
    assert rows.count() == 1 and timeline.input_value() == "motion-6-random_forest"
    assert timeline.locator("option").count() == 2
    page.locator("#paper-task").select_option("7")
    assert timeline.input_value() == "motion-random_forest"
    algorithm.select_option("xgboost")
    assert rows.count() == 9 and column(2) == ["XGB"] * 9
    assert timeline.locator("option").count() == 18
    timeline.select_option("motion")
    assert panel.get_attribute("data-fit") == "motion" and panel.locator("tbody tr").count() == 7
    assert "Trotting" in panel.text_content() and "Running" in panel.text_content()
    timeline.select_option("gait-6")
    assert page.locator("#paper-task").input_value() == "6"
    assert grid.locator('[data-action="paper-model-gait-6"]').get_attribute("aria-pressed") == "true"
    assert grid.locator('[data-action="paper-model-motion-6"]').get_attribute("aria-pressed") == "false"
    assert grid.locator(".tag").inner_text() == "Final pick"
    page.locator("#paper-session").select_option("3")
    algorithm.select_option("random_forest")
    page.locator("#paper-task").select_option("7")
    grid.get_by_role("button", name="Back to final pick").click()
    check_default()
    assert panel.get_attribute("data-fit") == "motion-6"
    assert page.locator("#paper-session").input_value() == "0"
    print("PASS algorithm filters, column sorting, recording synchronisation and final pick reset", flush=True)
