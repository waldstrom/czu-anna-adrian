/* Real Chromium startup regressions. Start the local Studio service first.
 * Uses one real synthetic-data import and audit; never starts model fitting.
 * Optional: STUDIO_URL, PLAYWRIGHT_MODULE, STUDIO_CHROMIUM_MODULE,
 * STUDIO_SCREENSHOTS, STUDIO_BROWSER_REPORT, STUDIO_EXPECT_EMPTY_WORKSPACE.
 * Set the latter to 1 when the service uses a brand-new empty data directory.
 * The failure cases deliberately
 * alter browser responses; the healthy case exercises the actual local API.
 */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {chromium:playwright} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const checks = [];
const expectedErrors = [];
const unexpectedErrors = [];
const pass = (name, detail={}) => { checks.push({name, pass:true, ...detail}); console.log('PASS', name, JSON.stringify(detail)); };

(async () => {
  let options = {headless:true};
  if (process.env.STUDIO_CHROMIUM_MODULE) {
    const {default:bundle} = await import(process.env.STUDIO_CHROMIUM_MODULE);
    options = {...options, executablePath:await bundle.executablePath(), args:bundle.args};
  }
  const browser = await playwright.launch(options);
  const base = (process.env.STUDIO_URL || 'http://127.0.0.1:8765').replace(/\/$/, '');
  const appPattern = '**/static/app.js*';
  const bootstrapPattern = '**/api/bootstrap*';
  const isBootstrap = request => new URL(request.url()).pathname === '/api/bootstrap';
  const makePage = async (name, contextOptions={}) => {
    const context = await browser.newContext({viewport:{width:1440,height:1000}, ...contextOptions});
    const page = await context.newPage();
    const trace = {name, pageErrors:[], consoleErrors:[], requests:[]};
    page.setDefaultTimeout(15000);
    page.on('pageerror', error => trace.pageErrors.push(error.message));
    page.on('console', message => { if (message.type()==='error') trace.consoleErrors.push(message.text()); });
    page.on('request', request => trace.requests.push({method:request.method(),path:new URL(request.url()).pathname}));
    return {context,page,trace};
  };
  const healthy = async page => {
    await page.locator('[data-action="load-demo"]').waitFor({timeout:20000});
    await page.waitForFunction(() => window.Studio && !Studio.getState().busy.bootstrap);
    assert.equal(await page.locator('#startup-error').count(),0);
    assert.equal(await page.locator('#step-content .loading-screen').count(),0);
    assert.equal(await page.evaluate(() => typeof window.StudioStartup?.ready),'function');
  };
  const failure = async page => {
    await page.locator('#startup-error').waitFor();
    assert.equal(await page.locator('#startup-error h1').innerText(),'The workspace could not start');
    assert.equal(await page.locator('#save-status').innerText(),'Startup needs attention');
    assert.equal(await page.locator('#step-content .loading-screen').count(),0);
    assert.equal(await page.locator('#startup-reload').isVisible(),true);
    const details = page.locator('#startup-error details');
    assert.equal(await details.count(),1);
    assert.equal(await details.getAttribute('open'),null);
  };
  const capture = async (page,name) => {
    if (!process.env.STUDIO_SCREENSHOTS) return;
    fs.mkdirSync(process.env.STUDIO_SCREENSHOTS,{recursive:true});
    await page.screenshot({path:path.join(process.env.STUDIO_SCREENSHOTS,name+'.png'),fullPage:false});
  };
  const finish = async (session, {injected=false}={}) => {
    const {context,trace}=session;
    assert.equal(trace.requests.filter(item=>item.method==='POST' && item.path==='/api/runs').length,0,'Startup tests must not train models.');
    if (injected) expectedErrors.push(trace);
    else {
      if(trace.pageErrors.length || trace.consoleErrors.length)unexpectedErrors.push(trace);
      assert.equal(trace.pageErrors.length,0,JSON.stringify(trace));
      assert.equal(trace.consoleErrors.length,0,JSON.stringify(trace));
    }
    await context.close();
  };
  try {
    const live = await makePage('healthy actual service');
    const staticResponses = {};
    for(const [file,mime] of [['/static/startup.js','javascript'],['/static/app.js','javascript'],['/static/styles.css','text/css']]) {
      const response = await live.page.request.get(base+file);
      assert.equal(response.status(),200,file);
      assert(response.headers()['content-type']?.includes(mime),`${file}: ${response.headers()['content-type']}`);
      assert.equal(response.headers()['x-content-type-options'],'nosniff');
      staticResponses[file]=response.headers()['content-type'];
    }
    const html=await live.page.request.get(base+'/index.html');
    assert.equal(html.status(),200);
    assert(/no-store/i.test(html.headers()['cache-control']||''),'The HTML shell must not retain an obsolete DOM contract.');
    const body=await html.text();
    const inlineGuard=body.search(/<script\b[^>]*\bid=["']studio-startup["']/i);
    assert(inlineGuard>=0 && inlineGuard<body.indexOf('/static/styles.css'),'The inline startup guard must execute before any blocking stylesheet.');
    assert(!/<script\b[^>]*\bsrc=["']\/static\/startup\.js/i.test(body),'Recovery must not require a second external script request.');
    assert(/\bid=["']version-label["'][^>]*>[^<]*\d+\.\d+\.\d+/.test(body),'The version must be visible in the initial HTML before JavaScript executes.');
    assert(/\bdata-studio-instance=/.test(body));
    assert(/<meta\b[^>]*name=["']studio-build["']/.test(body));
    assert(/\bid=["']startup-diagnostics-link["'][^>]*href=["']\/diagnostics["']|href=["']\/diagnostics["'][^>]*\bid=["']startup-diagnostics-link["']/.test(body));
    pass('Live static responses supply explicit MIME and no-store HTML; the hash-authorized inline guard precedes CSS and the initial shell contains version, instance and diagnostics',{contentTypes:staticResponses});
    await live.context.addInitScript(()=>{window.__startupInitialStorageCount=localStorage.length;});
    await live.page.goto(base+'/index.html');await healthy(live.page);
    assert(live.trace.requests.some(item=>item.path==='/api/bootstrap'));
    assert.equal(await live.page.locator('.step-button').count(),8);
    assert.equal(await live.page.evaluate(()=>window.__startupInitialStorageCount),0,'The healthy browser context must begin with empty localStorage.');
    if(process.env.STUDIO_EXPECT_EMPTY_WORKSPACE==='1') {
      const history=await live.page.request.get(base+'/api/runs');assert.equal(history.status(),200);
      assert.deepEqual((await history.json()).runs,[],'A brand-new workspace must contain no prior model runs.');
      const initial=await live.page.evaluate(()=>Studio.getState());
      assert.equal(initial.datasetId,null);assert.equal(initial.runId,null);assert.equal(initial.history.length,0);
      await live.page.locator('#empty-run-history').waitFor();
      pass('A completely fresh browser opens Data against an empty server data directory without a dataset, model or prior run',{dataDir:process.env.STUDIO_EMPTY_WORKSPACE||null,initialStorageKeys:0,historyRuns:0});
      await capture(live.page,'startup-empty-workspace-data');
    }
    await live.page.locator('[data-action="load-demo"]').click();
    await live.page.waitForFunction(()=>Studio.getState().dataset?.demo&&!Studio.getState().busy.upload,null,{timeout:30000});
    await live.page.locator('.step-button[data-step="audit"]').click();
    await live.page.locator('[data-action="audit"]').click();
    await live.page.waitForFunction(()=>!Studio.getState().busy.audit,null,{timeout:30000});
    const demoSnapshot=await live.page.evaluate(()=>Studio.getState());
    const audit=demoSnapshot.audit;
    assert(audit?.ok,JSON.stringify(audit?.errors));assert.equal(audit.summary.animal_count,7);
    await capture(live.page,'startup-healthy-synthetic-audit');
    pass('Healthy startup reaches the actual bootstrap API, eight-step interface, synthetic-data import and seven-animal audit',{rows:audit.summary.row_count});
    await finish(live);

    const mime=await makePage('injected text/plain app MIME');
    const mimeOverride=async route=>{const response=await route.fetch();await route.fulfill({response,headers:{...response.headers(),'content-type':'text/plain; charset=utf-8','x-content-type-options':'nosniff'}});};
    await mime.page.route(appPattern,mimeOverride);await mime.page.goto(base+'/index.html');await failure(mime.page);
    assert.equal(mime.trace.requests.filter(item=>item.path==='/api/bootstrap').length,0);
    assert(mime.trace.consoleErrors.some(message=>/MIME type|not executable|strict MIME/i.test(message)));
    await capture(mime.page,'startup-mime-failure-desktop');
    await mime.page.setViewportSize({width:390,height:844});
    assert.equal(await mime.page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+2),false);
    await capture(mime.page,'startup-mime-failure-mobile');
    await mime.page.evaluate(()=>localStorage.setItem('startup-regression-preserve','keep this draft marker'));
    await mime.page.unroute(appPattern,mimeOverride);
    await mime.page.locator('#startup-reload').click();await healthy(mime.page);
    assert.equal(await mime.page.evaluate(()=>localStorage.getItem('startup-regression-preserve')),'keep this draft marker');
    pass('Wrong JavaScript MIME reproduces zero bootstrap requests but now shows a responsive failure card; reload recovers without clearing storage');
    await finish(mime,{injected:true});

    const stalledCSS=await makePage('stylesheet pending before deferred main script');
    await stalledCSS.page.clock.install();
    let heldCSS,signalCSS;const cssStarted=new Promise(resolve=>signalCSS=resolve);
    await stalledCSS.page.route('**/static/styles.css*',route=>{heldCSS=route;signalCSS();});
    const appDownloaded=stalledCSS.page.waitForResponse(response=>new URL(response.url()).pathname==='/static/app.js');
    await stalledCSS.page.goto(base+'/index.html',{waitUntil:'commit'});await cssStarted;
    await (await appDownloaded).finished();
    await stalledCSS.page.locator('#step-content').waitFor({state:'attached'});
    await stalledCSS.page.waitForFunction(()=>typeof window.StudioStartup==='object');
    assert.equal(stalledCSS.trace.requests.filter(item=>item.path==='/api/bootstrap').length,0);
    await stalledCSS.page.clock.fastForward(16000);await failure(stalledCSS.page);
    assert.equal(stalledCSS.trace.requests.filter(item=>item.path==='/api/bootstrap').length,0);
    await heldCSS.continue();await healthy(stalledCSS.page);
    pass('The inline guard executes while CSS is stalled, explains the deferred-script timeout, and lets Data recover when CSS is released');
    await finish(stalledCSS);

    const stale=await makePage('injected stale HTML shell');
    await stale.page.route(base+'/index.html',async route=>{const response=await route.fetch();const original=await response.text();const modified=original.replace(/\s*<input\b[^>]*\bid=["']manuscript-file["'][^>]*>/i,'');assert.notEqual(original,modified);await route.fulfill({response,body:modified});});
    await stale.page.goto(base+'/index.html');await failure(stale.page);
    assert.equal(stale.trace.requests.filter(item=>item.path==='/api/bootstrap').length,0);
    assert(stale.trace.pageErrors.some(message=>/addEventListener|null/.test(message)));
    pass('A stale shell missing manuscript-file shows the startup diagnostic instead of the unchanged loading screen');
    await finish(stale,{injected:true});

    for(const [name,kind] of [['blocked app request','blocked'],['app syntax error','syntax']]) {
      const session=await makePage('injected '+name);
      await session.page.route(appPattern,async route=>{if(kind==='blocked')return route.abort('blockedbyclient');const response=await route.fetch();await route.fulfill({response,body:(await response.text())+'\nconst deliberateStartupSyntaxError = ;\n'});});
      await session.page.goto(base+'/index.html');await failure(session.page);
      assert.equal(session.trace.requests.filter(item=>item.path==='/api/bootstrap').length,0);
      if(kind==='syntax')assert(session.trace.pageErrors.some(message=>/Unexpected token|SyntaxError/i.test(message)));
      pass(`Injected ${name} produces a visible startup diagnostic before any bootstrap request`);
      await finish(session,{injected:true});
    }

    const service=await makePage('injected bootstrap HTTP 500');
    const preservedConfig=JSON.parse(JSON.stringify(demoSnapshot.config));
    preservedConfig.features.window_seconds=2;preservedConfig.features.stride_seconds=2;
    preservedConfig.metadata.startup_preserve_note='Keep these saved analysis choices across startup failure';
    const savedKey='deer-validation-studio:draft:v1';
    const savedDraft=JSON.stringify({schema_version:1,config:preservedConfig,dataset_id:demoSnapshot.datasetId,run_id:null,step:'data',analysis_mode:'single',synthetic_ids:[demoSnapshot.datasetId]});
    const seedDraft=async context=>context.addInitScript(({key,draft})=>{if(!sessionStorage.getItem('startup-test-draft-seeded')){localStorage.setItem(key,draft);sessionStorage.setItem('startup-test-draft-seeded','yes');}},{key:savedKey,draft:savedDraft});
    await seedDraft(service.context);
    const serviceOverride=route=>route.fulfill({status:500,json:{detail:'Injected startup service failure'}});
    await service.page.route(bootstrapPattern,serviceOverride);await service.page.goto(base+'/index.html');
    await service.page.locator('[data-action="bootstrap"]').waitFor();
    assert((await service.page.locator('#step-content').innerText()).includes('Injected startup service failure'));
    assert.equal(await service.page.locator('#save-status').innerText(),'Connection needed');
    assert.equal(await service.page.locator('#step-content .loading-screen').count(),0);
    assert.equal(await service.page.evaluate(key=>localStorage.getItem(key),savedKey),savedDraft);
    await service.page.reload();await service.page.locator('[data-action="bootstrap"]').waitFor();
    assert.equal(await service.page.evaluate(key=>localStorage.getItem(key),savedKey),savedDraft);
    pass('Failed bootstrap and reload preserve the exact stored draft, selected dataset ID, feature settings and author notes');
    assert.equal(service.trace.pageErrors.length,0,JSON.stringify(service.trace));
    await service.page.unroute(bootstrapPattern,serviceOverride);
    let releaseReconnect,signalReconnect;const reconnectGate=new Promise(resolve=>releaseReconnect=resolve),reconnectStarted=new Promise(resolve=>signalReconnect=resolve);let reconnectRequests=0;
    const reconnectOverride=async route=>{reconnectRequests++;const response=await route.fetch();signalReconnect();await reconnectGate;await route.fulfill({response});};
    await service.page.route(bootstrapPattern,reconnectOverride);
    await service.page.evaluate(()=>{void Studio.bootstrap();void Studio.bootstrap();});
    await reconnectStarted;
    assert.equal(reconnectRequests,1);
    assert.equal(await service.page.locator('[data-action="bootstrap"]').isDisabled(),true);
    releaseReconnect();await healthy(service.page);await service.page.unroute(bootstrapPattern,reconnectOverride);
    assert.equal(reconnectRequests,1);
    const restored=await service.page.evaluate(()=>Studio.getState());
    assert.equal(restored.datasetId,demoSnapshot.datasetId);assert.equal(restored.config.features.window_seconds,2);
    assert.equal(restored.config.metadata.startup_preserve_note,preservedConfig.metadata.startup_preserve_note);
    pass('Bootstrap HTTP 500 is explained with Reconnect, and reconnection restores the existing draft after service recovery');
    pass('Two overlapping bootstrap calls issue exactly one request and keep Reconnect disabled until completion');
    await finish(service,{injected:true});

    const lateMetadata=await makePage('optional history failure and delayed author metadata');
    await seedDraft(lateMetadata.context);
    let releaseMetadata,signalMetadata;const metadataGate=new Promise(resolve=>releaseMetadata=resolve),metadataStarted=new Promise(resolve=>signalMetadata=resolve);
    const metadataPattern=`**/api/datasets/${demoSnapshot.datasetId}/metadata`;
    await lateMetadata.page.route(metadataPattern,async route=>{const response=await route.fetch();signalMetadata();await metadataGate;await route.fulfill({response});});
    await lateMetadata.page.route('**/api/runs',route=>route.fulfill({status:500,json:{detail:'Injected startup history failure'}}));
    const historyFailed=lateMetadata.page.waitForResponse(response=>new URL(response.url()).pathname==='/api/runs'&&response.status()===500);
    await lateMetadata.page.goto(base+'/index.html');await metadataStarted;await historyFailed;await healthy(lateMetadata.page);
    await lateMetadata.page.locator('#sidebar-history [role="status"][data-history-error]').waitFor();
    assert((await lateMetadata.page.locator('#sidebar-history').innerText()).includes('You can start a new analysis'));
    assert.equal(await lateMetadata.page.locator('[data-action="bootstrap"]').count(),0);
    assert.equal(await lateMetadata.page.evaluate(()=>Studio.getState().datasetId),demoSnapshot.datasetId);
    releaseMetadata();await lateMetadata.page.waitForFunction(()=>!Studio.getState().busy.metadata);
    await healthy(lateMetadata.page);
    const afterMetadata=await lateMetadata.page.evaluate(()=>Studio.getState());
    assert.equal(afterMetadata.config.features.window_seconds,2);
    assert.equal(afterMetadata.config.metadata.startup_preserve_note,preservedConfig.metadata.startup_preserve_note);
    assert.notEqual(await lateMetadata.page.locator('#save-status').innerText(),'Connection needed');
    assert.equal(lateMetadata.trace.pageErrors.length,0,JSON.stringify(lateMetadata.trace));
    pass('Optional history HTTP 500 does not block Data or discard the restored dataset and author notes; late metadata completion stays usable');
    await finish(lateMetadata,{injected:true});

    const slowHistory=await makePage('pending optional history in a fresh browser');
    await slowHistory.page.clock.install();
    const historyRoutes=[];
    await slowHistory.page.route('**/api/runs',route=>{historyRoutes.push(route);});
    const historyStarted=slowHistory.page.waitForRequest(request=>new URL(request.url()).pathname==='/api/runs');
    await slowHistory.page.goto(base+'/index.html');await historyStarted;await healthy(slowHistory.page);
    assert.equal(await slowHistory.page.evaluate(()=>Studio.getState().datasetId),null);
    assert.equal(await slowHistory.page.evaluate(()=>Studio.getState().runId),null);
    assert.equal(historyRoutes.length,1);
    await slowHistory.page.clock.fastForward(16000);await healthy(slowHistory.page);
    await slowHistory.page.locator('#sidebar-history [role="status"][data-history-error]').waitFor();
    assert.equal(await slowHistory.page.locator('[data-action="bootstrap"]').count(),0);
    for(const route of historyRoutes){try{await route.abort();}catch(_){}}
    pass('The first Data screen opens while optional run history is still pending and remains usable after its deadline');
    await finish(slowHistory,{injected:true});

    const timeout=await makePage('injected stalled bootstrap with controlled clock');
    assert.equal(typeof timeout.page.clock?.install,'function','This regression requires Playwright Clock support.');
    await timeout.page.clock.install();
    const heldRoutes=[];
    await timeout.page.route(bootstrapPattern,route=>{heldRoutes.push(route);});
    const bootstrapStarted=timeout.page.waitForRequest(isBootstrap);
    await timeout.page.goto(base+'/index.html');await bootstrapStarted;
    await timeout.page.clock.fastForward(16000);
    await timeout.page.locator('[data-action="bootstrap"]').waitFor();
    const timeoutText=await timeout.page.locator('#step-content').innerText();
    assert(timeoutText.includes('within 15 seconds'),timeoutText);
    assert.equal(await timeout.page.locator('#save-status').innerText(),'Connection needed');
    assert.equal(await timeout.page.locator('#step-content .loading-screen').count(),0);
    assert.equal(timeout.trace.pageErrors.length,0,JSON.stringify(timeout.trace));
    for(const route of heldRoutes){try{await route.abort();}catch(_){}}
    pass('A stalled initial bootstrap is aborted after its real 15-second application deadline, advanced with Playwright Clock');
    await finish(timeout,{injected:true});

    const silent=await makePage('injected nonstarting app with controlled clock');
    await silent.page.clock.install();
    await silent.page.route(appPattern,route=>route.fulfill({status:200,contentType:'text/javascript',body:'/* Deliberately does not initialize Studio. */'}));
    await silent.page.goto(base+'/index.html');await silent.page.clock.fastForward(16000);await failure(silent.page);
    assert.equal(silent.trace.requests.filter(item=>item.path==='/api/bootstrap').length,0);
    assert((await silent.page.locator('#startup-error details').innerText()).includes('Technical details'));
    await silent.page.locator('#startup-error summary').click();
    assert((await silent.page.locator('#startup-error pre').innerText()).includes('within 15 seconds'));
    pass('The independent guard explains a main script that never starts instead of leaving an indefinite loading screen');
    await finish(silent);

    const storage=await makePage('localStorage denied');
    await storage.context.addInitScript(()=>Object.defineProperty(window,'localStorage',{get(){throw new DOMException('Storage disabled for startup test','SecurityError');}}));
    await storage.page.goto(base+'/index.html');await healthy(storage.page);
    assert.equal(await storage.page.locator('#save-status').innerText(),'Export to save');
    pass('Denied localStorage still opens the Data screen and reports the available export fallback');
    await finish(storage);

    const disabled=await makePage('JavaScript disabled',{javaScriptEnabled:false});
    await disabled.page.goto(base+'/index.html');
    assert.equal(await disabled.page.locator('.noscript').isVisible(),true);
    assert((await disabled.page.locator('.noscript').innerText()).includes('JavaScript is required'));
    assert.equal(disabled.trace.requests.filter(item=>item.path==='/api/bootstrap').length,0);
    pass('Disabled JavaScript exposes the native enable-JavaScript explanation');
    await finish(disabled);

    const report={result:'passed',mode:'Actual Chromium; live local service plus explicitly injected startup failures; synthetic audit only, no model fitting',emptyServerDataDir:process.env.STUDIO_EMPTY_WORKSPACE||null,checks,expectedInjectedErrors:expectedErrors,unexpectedErrors};
    if(process.env.STUDIO_BROWSER_REPORT)fs.writeFileSync(process.env.STUDIO_BROWSER_REPORT,JSON.stringify(report,null,2));
    console.log(JSON.stringify({result:report.result,checks:checks.length,unexpectedErrors:unexpectedErrors.length}));
  } finally {await browser.close();}
})().catch(error=>{
  console.error(error);
  if(process.env.STUDIO_BROWSER_REPORT)fs.writeFileSync(process.env.STUDIO_BROWSER_REPORT,JSON.stringify({result:'failed',checks,expectedInjectedErrors:expectedErrors,unexpectedErrors,error:error.stack},null,2));
  process.exitCode=1;
});
