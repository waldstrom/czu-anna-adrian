"""Offline review safety, shared paragraph decisions and export round trips."""
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("build_additional_review", ROOT / "scripts" / "build_additional_review.py")
BUILDER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILDER)


def fixture():
    unsafe = '</script><img data-hazard="yes" src=x onerror="window.reviewAttack=true">'
    return {
        "schema_version": 1, "sources": [{"code": "TEST", "filename": "synthetic-only.docx", "sha256": "a" * 64}],
        "summary": {"editor_comments_already_in_original_review": 32},
        "items": [
            {"id": "AR01", "title": "Synthetic first comment", "easy_summary": unsafe,
             "comment_text": unsafe, "anchor_text": "Original source.", "editIds": ["AD01"],
             "source": {"comment_id": "1", "anchors": [{"word_para_id": "TEST0001", "accepted_text": unsafe}]}},
            {"id": "AR02", "title": "Synthetic shared comment", "easy_summary": "Same paragraph.",
             "comment_text": "Second request.", "anchor_text": "Original source.", "editIds": ["AD01"]},
        ],
        "proposed_edits": [
            {"id": "AD01", "title": "Shared synthetic paragraph", "before": unsafe, "after": "Proposed draft.",
             "prerequisites": ["Run the proposed analysis before describing completed work."],
             "result_status": "Prospective; no study result", "source_locators": [{"word_para_id": "TEST0001"}]},
            {"id": "AD02", "title": "Second synthetic paragraph", "before": "Second original.", "after": "Second proposed.",
             "prerequisites": [], "source_locators": []},
        ],
        "author_replies": [], "tracked_changes": [], "supplement_findings": [],
    }


class AdditionalReviewTests(unittest.TestCase):
    def test_source_text_cannot_terminate_embedded_script_or_create_markup(self):
        data = fixture()
        html = BUILDER.build_html(data)
        self.assertEqual(html.count("</script>"), 3)
        self.assertNotIn('<img data-hazard="yes"', html)
        match = re.search(r'<script id="review-data" type="application/json">(.*?)</script>', html, re.S)
        self.assertEqual(json.loads(match.group(1)), data)
        self.assertNotIn("innerHTML", html)

    def test_shared_references_are_valid_and_unknown_or_duplicate_edits_fail(self):
        BUILDER.validate_payload(fixture())
        changed = fixture()
        changed["items"][0]["editIds"] = ["AD99"]
        with self.assertRaisesRegex(ValueError, "unknown shared"):
            BUILDER.build_html(changed)
        changed = fixture()
        changed["proposed_edits"].append(deepcopy(changed["proposed_edits"][0]))
        with self.assertRaisesRegex(ValueError, "unique AD"):
            BUILDER.build_html(changed)

    def test_source_fingerprint_is_stable_and_changes_when_the_paragraph_changes(self):
        data = fixture()
        initial = BUILDER.build_html(data)
        same = BUILDER.build_html(json.loads(json.dumps(data)))
        self.assertEqual(initial, same)
        changed = deepcopy(data)
        changed["proposed_edits"][0]["after"] = "A new source draft."
        pattern = r'var FINGERPRINT = "([a-f0-9]{64})"'
        self.assertNotEqual(re.search(pattern, initial).group(1),
                            re.search(pattern, BUILDER.build_html(changed)).group(1))

    def test_generated_study_page_matches_documentary_source_and_keeps_reply_counts_separate(self):
        source = ROOT / "validation_studio" / "additional_review_items.json"
        if not source.exists():
            self.skipTest("Documentary audit source is not installed.")
        data = json.loads(source.read_text(encoding="utf-8"))
        self.assertEqual(len(data["items"]), 22)
        self.assertEqual(len(data["author_replies"]), 4)
        self.assertEqual(data["summary"]["commented_document_comments"], 58)
        self.assertEqual(data["summary"]["total_editor_and_reviewer_comments"], 54)
        self.assertEqual((ROOT / "validation_studio" / "static" / "additional-review.html").read_text(encoding="utf-8"),
                         BUILDER.build_html(data))
        self.assertTrue(any("LOOCV" in row["title"] for row in data["proposed_edits"]))
        self.assertTrue(any("Optuna" in json.dumps(row) or "optuna" in json.dumps(row) for row in data["author_replies"]))

    @unittest.skipUnless(os.environ.get("STUDIO_CHROMIUM_MODULE") and os.environ.get("PLAYWRIGHT_MODULE"),
                         "Set PLAYWRIGHT_MODULE and STUDIO_CHROMIUM_MODULE for the real offline Chromium smoke test.")
    def test_real_browser_shared_decisions_and_json_html_restore(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            html = directory / "additional-review.html"
            html.write_text(BUILDER.build_html(fixture()), encoding="utf-8")
            script = directory / "smoke.cjs"
            script.write_text(BROWSER_SMOKE, encoding="utf-8")
            node = os.environ.get("CODEX_PRIMARY_RUNTIME_NODE", "node")
            completed = subprocess.run([node, str(script), html.as_uri(), str(directory)],
                                       capture_output=True, text=True, timeout=90)
            self.assertEqual(completed.returncode, 0, completed.stdout + "\n" + completed.stderr)
            self.assertIn("PASS shared decisions and offline exports", completed.stdout)


BROWSER_SMOKE = r'''
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const {chromium}=require(process.env.PLAYWRIGHT_MODULE);
(async()=>{
  const {default:bundle}=await import(process.env.STUDIO_CHROMIUM_MODULE);
  const browser=await chromium.launch({headless:true,executablePath:await bundle.executablePath(),args:bundle.args});
  const context=await browser.newContext({acceptDownloads:true});
  const page=await context.newPage(),errors=[];
  page.on("pageerror",e=>errors.push(e.message));
  try{
    await page.goto(process.argv[2]);await page.waitForFunction(()=>window.AdditionalReview);
    assert.equal(await page.locator("img[data-hazard]").count(),0);
    assert.equal(await page.evaluate(()=>window.reviewAttack),undefined);
    await page.locator('[data-view="paragraphs"]').click();
    await page.locator("#after-AD01").fill("Custom reviewed paragraph — still prospective.");
    await page.locator("#notes-AD01").fill("Author must supply the remaining analysis.");
    await page.locator('#edit-AD01 [data-status-choice="accepted"]').click();
    await page.locator('#edit-AD02 [data-status-choice="rejected"]').click();
    assert.equal(await page.evaluate(()=>AdditionalReview.getState().decisions.AD01.status),"accepted");
    await page.locator('[data-view="comments"]').click();
    assert.equal(await page.locator("#comment-AR01 .pill.accepted").count(),1);
    assert.equal(await page.locator("#comment-AR02 .pill.accepted").count(),1);
    await page.reload();await page.waitForFunction(()=>window.AdditionalReview);
    assert.equal(await page.evaluate(()=>AdditionalReview.getState().decisions.AD01.status),"accepted");
    await page.locator('[data-view="paragraphs"]').click();
    await page.locator("#after-AD01").fill("Final custom wording <script>plain-text only</script>.");
    assert.equal(await page.evaluate(()=>AdditionalReview.getState().decisions.AD01.status),"pending");
    await page.locator('#edit-AD01 [data-status-choice="accepted"]').click();
    const [jsonDownload]=await Promise.all([page.waitForEvent("download"),page.locator('[data-action="export-json"]').first().click()]);
    const jsonPath=path.join(process.argv[3],"decisions.json");await jsonDownload.saveAs(jsonPath);
    const exported=JSON.parse(fs.readFileSync(jsonPath,"utf8"));assert.equal(Object.keys(exported.decisions).length,2);
    assert.equal(exported.decisions.AD02.status,"rejected");
    await page.locator('#edit-AD01 [data-status-choice="rejected"]').click();
    await page.locator('[data-view="exports"]').click();
    await page.locator("#import-file").setInputFiles(jsonPath);
    await page.waitForFunction(()=>AdditionalReview.getState().decisions.AD01.status==="accepted");
    const wrong={...exported,source_fingerprint:"wrong"};fs.writeFileSync(path.join(process.argv[3],"wrong.json"),JSON.stringify(wrong));
    await page.locator("#import-file").setInputFiles(path.join(process.argv[3],"wrong.json"));
    await page.waitForFunction(()=>document.getElementById("import-status").textContent.includes("different source version"));
    assert.equal(await page.evaluate(()=>AdditionalReview.getState().decisions.AD01.status),"accepted");
    const markdown=await page.evaluate(()=>AdditionalReview.exportMarkdown());
    assert(markdown.includes("Final custom wording"));assert(markdown.includes("Run the proposed analysis"));
    const [htmlDownload]=await Promise.all([page.waitForEvent("download"),page.locator('[data-action="export-html"]').first().click()]);
    const exportedPath=path.join(process.argv[3],"reviewed.html");await htmlDownload.saveAs(exportedPath);
    const reopened=await context.newPage();reopened.on("pageerror",e=>errors.push(e.message));await reopened.goto("file://"+exportedPath);
    await reopened.waitForFunction(()=>window.AdditionalReview);
    assert.equal(await reopened.evaluate(()=>AdditionalReview.getState().decisions.AD01.status),"accepted");
    assert.equal(await reopened.evaluate(()=>AdditionalReview.getState().decisions.AD01.after),"Final custom wording <script>plain-text only</script>.");
    assert.equal(await reopened.evaluate(()=>AdditionalReview.getState().decisions.AD02.status),"rejected");
    assert.equal(await reopened.locator("img[data-hazard]").count(),0);
    await reopened.setViewportSize({width:390,height:844});
    for(const view of ["overview","comments","paragraphs","sources","exports"]){
      await reopened.evaluate(v=>AdditionalReview.navigate(v),view);
      assert.equal(await reopened.evaluate(()=>document.documentElement.scrollWidth>innerWidth+2),false,"Overflow at390px in"+view);
    }
    assert.deepEqual(errors,[]);
    console.log("PASS shared decisions and offline exports");
  }finally{await browser.close();}
})().catch(error=>{console.error(error);process.exit(1);});
'''


if __name__ == "__main__":
    unittest.main()
