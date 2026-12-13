/* Focused real-Chromium contract tests for the recommended overnight interface.
 * No model fits or data mutations: local API responses are explicit fixtures.
 * Run with PLAYWRIGHT_MODULE, CHROMIUM_PATH, and optional STUDIO_SCREENSHOTS.
 */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const root = path.resolve(__dirname,'..');
const base = 'http://127.0.0.1:8765';
const studyId='a'.repeat(32), demoId='d'.repeat(32), runId='b'.repeat(32), oldId='c'.repeat(32), childId='e'.repeat(32);
const study={id:studyId,filename:'XGB_all_logger.csv',demo:false,created_at:'2026-12-11T18:00:00Z'};
const stages=[
  {id:'primary',label:'Primary 1-second validation',reason:'Leave one animal out, XGBoost and matched Random Forest.',required:true,status:'pending'},
  {id:'without_magnetometer',label:'Remove the magnetometer',reason:'Acceleration and derived VeDBA on the same held-out animals.',required:true,status:'pending'},
  {id:'without_vedba',label:'Remove derived VeDBA',reason:'Preserve the remaining feature family and fixed folds.',required:true,status:'pending'},
  {id:'blocked_15s',label:'15-second temporal sensitivity',reason:'Predeclared temporal blocks with an exclusion gap.',required:true,status:'pending'},
  {id:'blocked_60s',label:'60-second temporal sensitivity',reason:'Longer blocks test the temporal separation sensitivity.',required:true,status:'pending'},
  {id:'window_2s',label:'2-second output epochs',reason:'Secondary check after primary evidence.',required:false,status:'pending'},
  {id:'window_3s',label:'3-second output epochs',reason:'Secondary check after primary evidence.',required:false,status:'pending'},
  {id:'axes_only',label:'Acceleration axes only',reason:'Remove both magnetometer and derived VeDBA.',required:false,status:'pending'},
  {id:'window_01s',label:'0.1-second output epochs',reason:'Last priority; record single-sample feature limits.',required:false,status:'pending'}
];
const copy=value=>JSON.parse(JSON.stringify(value));
const fixture = overrides => ({
  datasets:[copy(study),{id:demoId,filename:'SYNTHETIC-demo.csv',demo:true,created_at:'2026-12-11T19:00:00Z'}],
  runs:[],study_available:true,default_hours:12,threads:16,
  plan:{ok:true,config:{},stages:copy(stages),assumptions:['Fractional timestamps are reconstructed within source seconds.','A 1-second output epoch is distinct from 1-Hz acquisition.']},
  ...overrides
});
const makeRun=(status='running')=>({id:runId,dataset_id:studyId,filename:study.filename,kind:'overnight',status,created_at:'2026-12-11T19:20:00Z',updated_at:'2026-12-11T20:10:00Z',progress:{message:'Primary validation · fold 3 of 7',completed:2,total:9},result:{kind:'overnight',status,stages:copy(stages)}});

(async()=>{
  const options={headless:true};
  if(process.env.CHROMIUM_PATH) options.executablePath=process.env.CHROMIUM_PATH;
  else if(fs.existsSync('/usr/lib/chromium/chromium')) options.executablePath='/usr/lib/chromium/chromium';
  const browser=await chromium.launch(options);
  const checks=[];
  const pass=name=>{checks.push(name);console.log('PASS',name);};
  const session=async(f,query='')=>{
    const context=await browser.newContext({viewport:{width:1440,height:1100}});
    const page=await context.newPage(), requests=[],errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.setDefaultTimeout(12000);
    await page.route(base+'/**',async route=>{
      const request=route.request(),url=new URL(request.url()),pathname=url.pathname;
      requests.push({path:pathname,method:request.method(),body:request.postDataJSON?.()});
      const json=(data,status=200)=>route.fulfill({status,contentType:'application/json',json:data});
      if(pathname==='/overnight.html') return route.fulfill({contentType:'text/html',body:fs.readFileSync(path.join(root,'validation_studio/static/overnight.html'),'utf8')});
      if(pathname.startsWith('/static/')) {
        const file=path.basename(pathname),mime=file.endsWith('.js')?'text/javascript':'text/css';
        return route.fulfill({contentType:mime,body:fs.readFileSync(path.join(root,'validation_studio/static',file),'utf8')});
      }
      if(pathname==='/api/bootstrap') return f.bootstrapError?json({detail:'Injected unavailable bootstrap'},500):json({session_token:'test-session',service:{version:'test',build_id:'test-build',instance_id:'ui-test'}});
      if(pathname==='/api/overnight') return json({datasets:f.datasets,runs:f.runs,study_available:f.study_available,default_hours:f.default_hours,threads:f.threads,active_run:f.runs.find(r=>['running','queued','pausing'].includes(r.status))||null});
      if(pathname===`/api/datasets/${studyId}/overnight-plan`) return json(f.plan);
      if(pathname==='/api/study-data/import') {f.datasets=[copy(study)];return json(study);}
      if(pathname==='/api/overnight/start') {
        if(f.startError) return json({detail:f.startError},409);
        const next=makeRun(f.runs.some(r=>r.status==='running')?'queued':'running');
        f.runs=[next,...f.runs];return json(next);
      }
      if(pathname===`/api/runs/${runId}/resume`) {f.runs[0].status='running';return json(f.runs[0]);}
      if(pathname===`/api/runs/${runId}/pause`) {f.runs[0].status='pausing';return json(f.runs[0]);}
      if(pathname===`/api/runs/${runId}/multitemporal`) {
        if(request.method()==='POST') {f.child=f.child||{id:childId,parent_run_id:runId,kind:'multitemporal',status:'waiting',progress:{message:'Waiting for all overnight stages.'}};return json(f.child);}
        return json({run:f.child||null});
      }
      if(pathname===`/api/runs/${childId}/pause`) {f.child.status='paused';return json(f.child);}
      if(pathname===`/api/runs/${childId}/resume`) {f.child.status='waiting';return json(f.child);}
      if(pathname===`/api/runs/${childId}/cancel`) {f.child.status='cancelled';return json(f.child);}
      if(pathname.startsWith('/api/runs/')&&request.method()==='GET') {
        const saved=f.runs.find(r=>pathname===`/api/runs/${r.id}`);
        if(saved)return json(saved);
      }
      return json({detail:'Unimplemented fixture route: '+pathname},404);
    });
    await page.goto(base+'/overnight.html'+query);
    await page.waitForFunction(()=>window.OvernightStudio&&!OvernightStudio.getState().busy);
    return {context,page,requests,errors,f};
  };
  const finish=async s=>{assert.deepEqual(s.errors,[]);await s.context.close();};
  const screenshot=async(s,name)=>{
    if(!process.env.STUDIO_SCREENSHOTS)return;
    fs.mkdirSync(process.env.STUDIO_SCREENSHOTS,{recursive:true});
    await s.page.screenshot({path:path.join(process.env.STUDIO_SCREENSHOTS,name+'.png'),fullPage:true});
  };
  try {
    const normal=await session(fixture());
    assert.equal(await normal.page.locator('#primary').innerText(),'Start overnight revision');
    assert.equal(await normal.page.evaluate(()=>OvernightStudio.getState().dataset.id),studyId);
    assert.equal(normal.requests.filter(r=>r.path==='/api/overnight/start').length,0);
    assert.equal(await normal.page.locator('select').count(),0);
    await screenshot(normal,'overnight-ready-desktop');
    await normal.page.locator('#primary').click();
    await normal.page.waitForFunction(()=>OvernightStudio.getState().run?.status==='running'&&!OvernightStudio.getState().busy);
    assert.deepEqual(normal.requests.find(r=>r.path==='/api/overnight/start').body,{dataset_id:studyId,hours:12});
    assert.equal(normal.requests.filter(r=>r.path==='/api/overnight/start').length,1);
    await normal.page.locator('#stop').click();
    await normal.page.waitForFunction(()=>OvernightStudio.getState().run?.status==='pausing');
    assert.equal(normal.requests.filter(r=>r.path.endsWith('/cancel')).length,0);
    assert.equal(await normal.page.locator('#stop').isDisabled(),true);
    pass('Automatically selects actual study data, freezes server choices, starts once, and requests a soft pause without cancelling');
    await finish(normal);

    const extra=await session(fixture({runs:[makeRun('running')]}));
    assert.equal(await extra.page.locator('#temporal-add').isEnabled(),true);
    const above=await extra.page.locator('#primary').boundingBox(),below=await extra.page.locator('#temporal-add').boundingBox();
    assert(below.y>above.y);
    await extra.page.locator('#temporal-add').click();
    await extra.page.waitForFunction(()=>OvernightStudio.getState().child?.status==='waiting'&&!OvernightStudio.getState().busy);
    assert.equal(await extra.page.locator('#temporal-add').isDisabled(),true);
    assert.equal(extra.requests.filter(r=>r.path.endsWith('/multitemporal')&&r.method==='POST').length,1);
    assert.equal(await extra.page.evaluate(()=>OvernightStudio.getState().run.status),'running');
    await extra.page.locator('#temporal-pause').click();
    await extra.page.waitForFunction(()=>OvernightStudio.getState().child?.status==='paused'&&!OvernightStudio.getState().busy);
    await extra.page.locator('#temporal-resume').click();
    await extra.page.waitForFunction(()=>OvernightStudio.getState().child?.status==='waiting'&&!OvernightStudio.getState().busy);
    await extra.page.reload();
    await extra.page.waitForFunction(()=>OvernightStudio.getState().child?.status==='waiting'&&!OvernightStudio.getState().busy);
    await screenshot(extra,'temporal-context-waiting-desktop');
    await extra.page.setViewportSize({width:390,height:844});
    assert.equal(await extra.page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+2),false);
    await screenshot(extra,'temporal-context-waiting-mobile');
    await extra.page.locator('#temporal-cancel').click();
    await extra.page.waitForFunction(()=>OvernightStudio.getState().child?.status==='cancelled'&&!OvernightStudio.getState().busy);
    assert.equal(extra.requests.filter(r=>r.path===`/api/runs/${runId}/cancel`).length,0);
    pass('Additional context button is below overnight controls; queue persists on reload, pauses/resumes/stops independently, and fits mobile');
    await finish(extra);

    const empty=await session(fixture({datasets:[]}));
    await empty.page.locator('#primary').click();
    await empty.page.waitForFunction(()=>OvernightStudio.getState().run?.status==='running'&&!OvernightStudio.getState().busy);
    assert.equal(empty.requests.filter(r=>r.path==='/api/study-data/import').length,1);
    assert.equal(empty.requests.filter(r=>r.path==='/api/overnight/start').length,1);
    pass('A fresh workspace imports repository study data and starts in one click');
    await finish(empty);

    const legacy={id:oldId,kind:'single',status:'running',filename:'Existing study run',created_at:'2026-12-11T18:00:00Z',progress:{message:'Current validation is still running'}};
    const busy=await session(fixture({runs:[legacy]}));
    assert.equal(await busy.page.locator('#primary').isDisabled(),false);
    assert.equal(await busy.page.locator('#primary').innerText(),'Queue overnight after current run');
    assert.match(await busy.page.locator('#active-notice').innerText(),/existing run is still active/i);
    assert.equal(await busy.page.locator('#stop').isVisible(),false);
    await busy.page.locator('#primary').click();
    await busy.page.waitForFunction(()=>OvernightStudio.getState().run?.status==='queued'&&!OvernightStudio.getState().busy);
    assert.equal(busy.f.runs.find(r=>r.id===oldId).status,'running');
    assert.equal(busy.requests.filter(r=>r.path.endsWith('/cancel')).length,0);
    pass('An existing advanced analysis continues and the overnight revision queues behind it without cancellation');
    await finish(busy);

    const saved=makeRun('interrupted');
    saved.result.stages[0]={...saved.result.stages[0],status:'completed',report_html:'stages/primary/publication/report.html',metrics_csv:'stages/primary/metrics.csv'};
    saved.result.revision_packet={report_html:'revision_packet/revision_brief.html',manuscript_md:'revision_packet/manuscript_changes.md'};
    const resume=await session(fixture({runs:[saved]}));
    assert.equal(await resume.page.locator('#primary').innerText(),'Resume overnight revision');
    assert.equal(resume.requests.filter(r=>r.path.endsWith('/overnight-plan')).length,0);
    assert.equal(await resume.page.locator('a[href="/api/runs/'+runId+'/view/stages/primary/publication/report.html"]').count(),1);
    await screenshot(resume,'overnight-partial-desktop');
    await resume.page.locator('#primary').click();
    await resume.page.waitForFunction(()=>OvernightStudio.getState().run?.status==='running'&&!OvernightStudio.getState().busy);
    assert.deepEqual(resume.requests.find(r=>r.path.endsWith('/resume')).body,{hours:12});
    assert.equal(resume.requests.filter(r=>r.path==='/api/overnight/start').length,0);
    assert.equal(await resume.page.locator('#outputs-status').innerText(),'Partial evidence available');
    assert.equal(await resume.page.locator('a[href$="/download"]').count(),0);
    await resume.page.setViewportSize({width:390,height:844});
    assert.equal(await resume.page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+2),false);
    await screenshot(resume,'overnight-partial-mobile');
    pass('Interrupted work resumes its own frozen run and exposes completed-stage evidence while the remainder runs; mobile has no overflow');
    await finish(resume);

    const blocked=await session(fixture({plan:{ok:false,stages:copy(stages),errors:['Animal identity column is missing.']}}));
    assert.equal(await blocked.page.locator('#primary').isDisabled(),true);
    assert.match(await blocked.page.locator('#plan-warning').innerText(),/Animal identity column is missing/);
    assert.equal(blocked.requests.filter(r=>r.path==='/api/overnight/start').length,0);
    pass('Invalid preflight remains visible and prevents model fitting');
    await finish(blocked);

    const rejected=await session(fixture({startError:'Another worker started before this request.'}));
    await rejected.page.locator('#primary').click();
    await rejected.page.waitForFunction(()=>!OvernightStudio.getState().busy);
    assert.match(await rejected.page.locator('#error').innerText(),/Another worker started/);
    assert.equal(await rejected.page.evaluate(()=>OvernightStudio.getState().run),null);
    pass('A rejected launch does not falsely show a running or successful analysis');
    await finish(rejected);

    const unavailable=await session(fixture({datasets:[],study_available:false}));
    assert.equal(await unavailable.page.locator('#primary').innerText(),'Choose the study CSV or ZIP');
    assert.equal(await unavailable.page.locator('#primary').getAttribute('data-action'),'upload');
    pass('A missing archive asks for the study file without silently using demonstration data');
    await finish(unavailable);

    const bootstrap=await session(fixture({bootstrapError:true}));
    assert.match(await bootstrap.page.locator('#error').innerText(),/Injected unavailable bootstrap/);
    assert.equal(await bootstrap.page.locator('#primary').innerText(),'Reconnect to Studio');
    assert.equal(bootstrap.requests.filter(r=>r.path==='/api/overnight').length,0);
    pass('Startup API failure offers recovery without an endless loading state');
    await finish(bootstrap);

    const stale=await session(fixture(),'?studio_instance=wrong-instance');
    assert.match(await stale.page.locator('#error').innerText(),/another Studio instance/);
    assert.equal(stale.requests.filter(r=>r.path==='/api/overnight').length,0);
    pass('A launcher instance mismatch blocks use of another workspace');
    await finish(stale);

    console.log(JSON.stringify({passed:checks.length,checks},null,2));
  }finally{await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
