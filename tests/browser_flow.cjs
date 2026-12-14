/* Actual browser smoke test. Start the local service first.
 * npm install --no-save playwright
 * npx playwright install chromium
 * node tests/browser_flow.cjs
 * Optional: STUDIO_URL, PLAYWRIGHT_MODULE, STUDIO_CHROMIUM_MODULE.
 */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { chromium: playwright } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');

(async () => {
  let options = { headless: true };
  if (process.env.STUDIO_CHROMIUM_MODULE) {
    const { default: bundled } = await import(process.env.STUDIO_CHROMIUM_MODULE);
    options = { ...options, executablePath: await bundled.executablePath(), args: bundled.args };
  }
  const browser = await playwright.launch(options);
  const page = await browser.newPage({ viewport: { width: 1440, height: 1080 } });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  const url = process.env.STUDIO_URL || 'http://127.0.0.1:8765';
  const screenshots = process.env.STUDIO_SCREENSHOTS;
  const capture = async name => {
    if (screenshots) {
      fs.mkdirSync(screenshots, { recursive: true });
      await page.screenshot({ path: path.join(screenshots, name + '.png'), fullPage: true });
    }
  };
  try {
    await page.goto(url+'/index.html');
    await page.locator('[data-action="load-demo"]').waitFor({ timeout: 20000 });
    await capture('studio-overview');
    assert.equal(await page.locator('h1').count(), 1);
    await page.locator('[data-action="load-demo"]').click();
    await page.waitForFunction(() => window.Studio?.getState()?.datasetId, undefined, { timeout: 20000 });
    assert.equal(await page.evaluate(() => window.Studio.getState().dataset.demo), true);
    await page.locator('[data-action="goto"][data-step="audit"]').first().click();
    await page.locator('[data-action="audit"]').first().click();
    await page.waitForFunction(() => window.Studio.getState().audit?.ok, undefined, { timeout: 20000 });
    assert.equal(await page.evaluate(() => window.Studio.getState().audit.animals.length), 7);
    await capture('studio-audit');
    await page.locator('[data-action="goto"][data-step="features"]').first().click();
    await page.locator('[data-config="features.window_seconds"]').fill('2');
    await page.locator('[data-config="features.window_seconds"]').blur();
    assert.equal(await page.evaluate(() => window.Studio.getState().auditFresh), false);
    await page.locator('[data-config="features.window_seconds"]').fill('1');
    await page.locator('[data-config="features.window_seconds"]').blur();
    await page.locator('[data-action="goto"][data-step="validation"]').first().click();
    await page.locator('[data-action="preview-splits"]').click();
    await page.waitForFunction(() => window.Studio.getState().preview?.ok, undefined, { timeout: 20000 });
    const folds = await page.evaluate(() => window.Studio.getState().preview.folds);
    assert.equal(folds.length, 7);
    assert(folds.every(fold => fold.test_animals.every(animal => !fold.train_animals.includes(animal))));
    await capture('studio-folds');
    await page.locator('[data-action="goto"][data-step="models"]').first().click();
    await page.locator('[data-config="tuning.trials"]').fill('1');
    await page.locator('[data-config="tuning.trials"]').blur();
    await page.locator('[data-action="goto"][data-step="run"]').first().click();
    await page.locator('[data-action="start-run"]').click();
    await page.waitForFunction(() => !!window.Studio.getState().runId, undefined, { timeout: 30000 });
    const runId = await page.evaluate(() => window.Studio.getState().runId);
    console.log('Started actual browser run', runId);
    await page.waitForFunction(() => ['completed', 'failed', 'cancelled'].includes(window.Studio.getState().run?.status), undefined, { timeout: 180000 });
    const run = await page.evaluate(() => window.Studio.getState().run);
    assert.equal(run.status, 'completed', run.error || 'Run did not complete');
    assert.equal(run.result.demo, true);
    await page.locator('[data-action="goto"][data-step="results"]').first().click();
    await capture('studio-results');
    const body = await page.locator('body').innerText();
    assert(/synthetic/i.test(body));
    assert(/Random Forest/.test(body));
    const download = page.locator(`a[href="/api/runs/${runId}/download"]`).first();
    await download.waitFor();
    const [downloaded] = await Promise.all([page.waitForEvent('download'), download.click()]);
    assert.equal(await downloaded.failure(), null);
    await page.reload();
    await page.waitForFunction(id => window.Studio?.getState()?.runId === id, runId);
    await page.setViewportSize({ width: 390, height: 844 });
    await capture('studio-mobile');
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth + 2);
    assert.equal(overflow, false, 'Mobile layout has horizontal page overflow');
    await page.goto(url + '/revision-review.html');
    await page.waitForTimeout(300);
    assert(/Accept/i.test(await page.locator('body').innerText()));
    assert.equal(errors.length, 0, errors.join('\n'));
    console.log('PASS: real browser import, audit, dirty-state, seven animal holdouts, model run, results, ZIP, reconnect, mobile layout, manuscript decision page.');
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
