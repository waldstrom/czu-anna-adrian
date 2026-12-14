/* Real Chromium test of fixed temporal groups and separate Mag/VeDBA controls.
 * Use only synthetic data; launch against a fresh local Studio service.
 * Optional STUDIO_TEST_RUN=false verifies UI and preflight without model fitting.
 */
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {chromium:playwright}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const checks=[];
function pass(name,details={}){checks.push({name,pass:true,...details});console.log('PASS',name,JSON.stringify(details));}
async function main(){
  let launch={headless:true};
  if(process.env.STUDIO_CHROMIUM_MODULE){const {default:bundle}=await import(process.env.STUDIO_CHROMIUM_MODULE);launch={...launch,executablePath:await bundle.executablePath(),args:bundle.args};}
  const browser=await playwright.launch(launch),page=await browser.newPage({viewport:{width:1440,height:1050},acceptDownloads:true});
  const base=process.env.STUDIO_URL||'http://127.0.0.1:8769',errors=[];page.on('pageerror',error=>errors.push(error.message));
  const idle=()=>page.waitForFunction(()=>window.Studio&&!Object.values(Studio.getState().busy).some(Boolean),undefined,{timeout:30000});
  const go=step=>page.evaluate(value=>Studio.navigate(value),step);
  const fill=async(key,value)=>{await page.locator(`[data-config="${key}"]`).fill(String(value));await page.locator(`[data-config="${key}"]`).blur();};
  const capture=async(name)=>{if(process.env.STUDIO_SCREENSHOTS){fs.mkdirSync(process.env.STUDIO_SCREENSHOTS,{recursive:true});await page.locator('#toast-region').evaluate(element=>element.style.visibility='hidden');await page.screenshot({path:path.join(process.env.STUDIO_SCREENSHOTS,name+'.png'),fullPage:false});await page.locator('#toast-region').evaluate(element=>element.style.visibility='');}};
  const noOverflow=async name=>assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+2),false,name+' overflows horizontally');
  try{
    await page.goto(base+'/index.html');await idle();
    assert.equal(await page.evaluate(()=>Studio.getState().config.validation.block_seconds),15);
    assert.equal(await page.evaluate(()=>Studio.getState().config.validation.gap_seconds),3);
    assert.deepEqual(await page.evaluate(()=>Studio.sensorFlags()),{magnetometer:true,vedba:true});
    await page.locator('[data-action="load-demo"]').click();await idle();
    await go('features');await page.locator('[data-config="features.include_magnetometer"]').uncheck();await page.locator('[data-config="features.include_vedba"]').uncheck();
    assert.deepEqual(await page.evaluate(()=>Studio.sensorFlags()),{magnetometer:false,vedba:false});
    await go('data');for(const key of ['mag_x','mag_y','mag_z'])await page.locator(`[data-config="columns.${key}"]`).selectOption('');
    assert.equal(await page.evaluate(()=>Studio.validateConfig(Studio.getState().config,true).some(error=>error.path.startsWith('columns.mag_'))),false);
    await go('audit');await page.locator('[data-action="audit"]').first().click();await page.waitForFunction(()=>Studio.getState().audit?.ok&&!Studio.getState().busy.audit,undefined,{timeout:30000});
    await go('features');await page.locator('[data-config="features.include_magnetometer"]').check();await page.locator('[data-config="features.include_vedba"]').check();
    assert.equal(await page.evaluate(()=>Studio.validateConfig(Studio.getState().config,true).filter(error=>error.path.startsWith('columns.mag_')).length),3);
    await page.locator('[data-config="features.feature_set"][value="acceleration"]').check();assert.equal(await page.evaluate(()=>Studio.sensorFlags().magnetometer),false);assert.equal(await page.locator('[data-config="features.include_magnetometer"]').isDisabled(),true);
    await page.locator('[data-config="features.feature_set"][value="combined"]').check();assert.equal(await page.evaluate(()=>Studio.sensorFlags().magnetometer),true);
    await go('data');for(const key of ['mag_x','mag_y','mag_z'])await page.locator(`[data-config="columns.${key}"]`).selectOption(key);
    pass('Independent Mag and VeDBA switches, effective acceleration-family override, dynamic mapping and actual no-Mag audit');
    await go('validation');assert.equal(await page.locator('[data-config="validation.block_seconds"]').inputValue(),'15');
    await fill('validation.block_seconds',22.5);await fill('validation.gap_seconds',4.2);
    assert.equal(await page.evaluate(()=>Studio.getState().config.validation.block_seconds),22.5);assert.equal(await page.evaluate(()=>Studio.getState().config.validation.gap_seconds),4.2);
    await page.locator('[data-config="validation.strategy"][value="blocked_time"]').check();await fill('validation.block_seconds',15);await fill('validation.gap_seconds',3);await fill('validation.n_splits',3);await fill('validation.inner_splits',2);
    await page.locator('[data-action="preview-splits"]').click();await page.waitForFunction(()=>Studio.getState().previewFresh&&!Studio.getState().busy.preview,undefined,{timeout:30000});
    assert.equal(await page.evaluate(()=>Studio.getState().preview.folds.length),3);assert.equal(await page.evaluate(()=>Studio.getState().preview.folds.some(fold=>fold.same_animals_in_train_test?.length)),true);
    await page.locator('#temporal-block-settings').scrollIntoViewIfNeeded();await capture('sensor-temporal-blocks-desktop');await page.setViewportSize({width:390,height:844});await noOverflow('Temporal controls at390px');await capture('sensor-temporal-blocks-mobile');await page.setViewportSize({width:1440,height:1050});
    await fill('validation.block_seconds',20);assert.equal(await page.evaluate(()=>Studio.getState().previewFresh),false);assert.equal(await page.evaluate(()=>Studio.getState().config.validation.gap_seconds),3);
    await fill('validation.block_seconds',15);await page.locator('[data-config="validation.strategy"][value="leave_one_animal_out"]').check();
    pass('Editable15s fixed intervals, separate boundary gap, genuine temporal fold overlap and stale-preview handling');
    await go('models');await page.locator('[data-analysis-mode="campaign"]').check();await page.locator('[data-config="importance.enabled"]').first().uncheck();await page.locator('[data-model="xgboost"]').uncheck();await fill('tuning.trials',1);await fill('uncertainty.bootstrap_repeats',50);
    for(const group of ['temporal_windows','acquisition_hz','feature_sets'])await page.locator(`[data-campaign-toggle="${group}"]`).uncheck();await page.locator('[data-campaign="pose_addition"]').uncheck();
    assert.equal(await page.locator('[data-sensor-arm]').count(),4);
    assert.deepEqual(await page.evaluate(()=>Studio.getState().campaignOptions.sensor_ablations),['without_magnetometer']);
    const [download]=await Promise.all([page.waitForEvent('download'),page.locator('[data-action="export-config"]').first().click()]);const exported=JSON.parse(fs.readFileSync(await download.path(),'utf8'));assert.equal(exported.config.features.include_magnetometer,true);assert.equal(exported.config.features.include_vedba,true);assert.deepEqual(exported.campaign_plan.sensor_ablations,['without_magnetometer']);
    delete exported.campaign_plan.sensor_ablations;page.once('dialog',dialog=>dialog.accept());await page.locator('#config-file').setInputFiles({name:'older-campaign.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(exported))});await page.waitForFunction(()=>Studio.getState().campaignOptions.sensor_ablations.length===0);await page.locator('[data-campaign-toggle="sensor_ablations"]').check();
    assert.deepEqual(await page.evaluate(()=>Studio.getState().campaignOptions.sensor_ablations),['without_magnetometer']);
    for(const arm of ['without_vedba','without_both'])await page.locator('[data-campaign-array="sensor_ablations"][value="'+arm+'"]').check();
    assert.equal(await page.evaluate(()=>Studio.getState().campaignOptions.sensor_ablations.length),3);pass('Magnetometer-only preset, optional four-arm design, JSON export/import and preservation of older plan workloads');
    await go('features');await page.locator('[data-config="features.include_magnetometer"]').uncheck();await go('models');await page.locator('[data-ablation-prerequisite]').waitFor();await page.locator('[data-action="campaign-plan"]').first().click();await page.waitForFunction(()=>Studio.getState().campaignPlanFresh&&!Studio.getState().busy.campaignPlan,undefined,{timeout:30000});assert.equal(await page.evaluate(()=>Studio.getState().campaignPlan.can_run),false);
    await page.locator('[data-action="prepare-four-arm-baseline"]').click();assert.deepEqual(await page.evaluate(()=>Studio.sensorFlags()),{magnetometer:true,vedba:true});assert.equal(await page.evaluate(()=>Studio.getState().campaignPlanFresh),false);
    await page.locator('[data-action="campaign-plan"]').first().click();await page.waitForFunction(()=>Studio.getState().campaignPlanFresh&&!Studio.getState().busy.campaignPlan,undefined,{timeout:30000});let plan=await page.evaluate(()=>Studio.getState().campaignPlan);assert.equal(plan.can_run,true);assert.equal(plan.workload.runs,4);
    const flags=await page.evaluate(()=>Studio.getState().campaignPlan.scenarios.filter(item=>item.status==='ready').map(item=>{const f=Studio.sensorFlags(item.config);return`${f.magnetometer}/${f.vedba}`;}).sort());assert.deepEqual(flags,['false/false','false/true','true/false','true/true']);
    await page.locator('#sensor-ablation-design').scrollIntoViewIfNeeded();await capture('sensor-four-arm-desktop');await page.setViewportSize({width:390,height:844});await noOverflow('Four-arm controls at390px');await capture('sensor-four-arm-mobile');await page.setViewportSize({width:1440,height:1050});
    pass('Incomplete baseline blocked; explicit restoration produces all four unique Mag/VeDBA arms',{configurations:plan.workload.runs});
    await go('run');await page.evaluate(()=>Studio.setConfig('metadata.test_scope','SYNTHETIC four-arm browser integration',{render:true}));assert.equal(await page.locator('[data-action="start-run"]').isDisabled(),true);await page.locator('[data-action="campaign-plan"]').first().click();await page.waitForFunction(()=>Studio.getState().campaignPlanFresh&&!Studio.getState().busy.campaignPlan,undefined,{timeout:30000});
    let runId=null;
    if(process.env.STUDIO_TEST_RUN!=='false'){
      await page.locator('[data-action="start-run"]').click();await page.waitForFunction(()=>Studio.getState().runId,undefined,{timeout:30000});runId=await page.evaluate(()=>Studio.getState().runId);let run,last='',started=Date.now();
      while(Date.now()-started<480000){run=await page.evaluate(()=>Studio.getState().run);const message=run.progress?.message||run.status;if(last!==message){console.log('RUN',run.status,message);last=message;}if(['completed','failed','cancelled','interrupted'].includes(run.status))break;await page.waitForTimeout(1400);}
      assert.equal(run.status,'completed',run.error||'Campaign did not finish');assert.equal(run.result.demo,true);const scenarios=run.result.scenarios.filter(item=>item.result?.metrics);assert.equal(scenarios.length,4);
      for(const scenario of scenarios){const response=await page.request.get(`${base}/api/runs/${runId}/files/${scenario.relative_dir}/pipeline_manifest.json`);assert.equal(response.status(),200);const manifest=await response.json(),flags=manifest.effective_sensor_flags;assert.equal(manifest.feature_order.some(name=>name.startsWith('mag_')),flags.include_magnetometer);assert.equal(manifest.feature_order.some(name=>name.startsWith('vedba__')),flags.include_vedba);assert.equal(scenario.result.summary.outer_folds,7);const evidence=await page.request.get(`${base}/api/runs/${runId}/files/${scenario.relative_dir}/partition_isolation.json`);assert.equal(evidence.status(),200);}
      await go('results');await page.locator('#publication-gallery').waitFor();await capture('sensor-four-arm-results-desktop');await page.setViewportSize({width:390,height:844});await noOverflow('Four-arm results at390px');await page.setViewportSize({width:1440,height:1050});
      pass('Actual four-arm seven-animal RF campaign, feature manifests and partition-isolation exports',{runId,scenarios:4,figures:run.result.publication.figures.length});
    }
    await page.reload();await idle();assert.equal(await page.evaluate(()=>Studio.getState().config.validation.block_seconds),15);assert.equal(await page.evaluate(()=>Studio.getState().config.validation.gap_seconds),3);assert.equal(await page.evaluate(()=>Studio.getState().campaignOptions.sensor_ablations.length),3);assert.equal(errors.length,0,errors.join('\n'));pass('Reload persistence and zero browser JavaScript errors');
    const report={result:'passed',mode:'Actual Chromium, real local APIs, synthetic data',checks,pageErrors:errors,runId};if(process.env.STUDIO_BROWSER_REPORT)fs.writeFileSync(process.env.STUDIO_BROWSER_REPORT,JSON.stringify(report,null,2));console.log(JSON.stringify(report));
  }finally{await browser.close();}
}
main().catch(error=>{console.error(error);if(process.env.STUDIO_BROWSER_REPORT)fs.writeFileSync(process.env.STUDIO_BROWSER_REPORT,JSON.stringify({result:'failed',checks,error:error.stack},null,2));process.exitCode=1;});
