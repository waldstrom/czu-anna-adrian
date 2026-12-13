/* Optional real-browser UI regression; npm package playwright is required.
 * No study data are read and no models are fitted. HTTP responses are explicit
 * fixtures. Screenshots are saved only when DEER_UI_SCREENSHOTS is supplied.
 */
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {chromium}=require('playwright');
const root=path.resolve(__dirname,'..');
const parentId='b'.repeat(32),childId='e'.repeat(32),labId='f'.repeat(32),datasetId='a'.repeat(32);
const stages=['local','context','motion','weighted','rare-phase','pooled','raw-motion'].map((id,i)=>({id,label:id,features:[49,104,140,140,140,140,140][i],classes:i===5?6:7,status:'pending'}));
const parent={id:parentId,kind:'overnight',status:'completed',dataset_id:datasetId,filename:'XGB_all_logger.csv',result:{kind:'overnight',stages:[{id:'primary',label:'Primary analysis',status:'completed',report_html:'stages/primary/publication/report.html'}]}};
const child={id:childId,parent_run_id:parentId,kind:'multitemporal',status:'running',progress:{message:'xgboost: outer fold 4, trial 16/20'}};
let lab=null,preparation=null;
const requests=[],errors=[];
let browser;

(async()=>{
  const executablePath=process.env.DEER_BROWSER_PATH||(fs.existsSync('/usr/lib/chromium/chromium')?'/usr/lib/chromium/chromium':undefined);
  browser=await chromium.launch({headless:true,executablePath,args:['--no-sandbox']});
  const page=await browser.newPage({viewport:{width:1440,height:1080},deviceScaleFactor:1});
  page.on('pageerror',e=>errors.push(e.message));
  await page.route('**/*',async route=>{
    const request=route.request(),url=new URL(request.url()),method=request.method();
    requests.push({path:url.pathname,method});
    let value;
    if(url.pathname==='/overnight.html')return route.fulfill({contentType:'text/html',body:fs.readFileSync(path.join(root,'validation_studio/static/overnight.html'),'utf8')});
    if(url.pathname.startsWith('/static/'))return route.fulfill({contentType:url.pathname.endsWith('.js')?'text/javascript':'text/css',body:fs.readFileSync(path.join(root,'validation_studio/static',path.basename(url.pathname)),'utf8')});
    if(url.pathname==='/api/bootstrap')value={session_token:'fixture-token',service:{version:'browser fixture',instance_id:'fixture'}};
    else if(url.pathname==='/api/overnight')value={datasets:[{id:datasetId,filename:parent.filename}],runs:[parent,child],active_run:child,threads:16,default_hours:12,study_available:true};
    else if(url.pathname===`/api/runs/${parentId}`)value=parent;
    else if(url.pathname===`/api/runs/${parentId}/multitemporal`)value={run:child};
    else if(url.pathname==='/api/revision-lab')value={source:{available:true,source_kind:'repository_revision',file_count:15,total_bytes:630000000},run:lab,preparation};
    else if(url.pathname==='/api/revision-lab/start'){
      assert.equal(request.headers()['x-studio-token'],'fixture-token');
      preparation={id:'prep',status:'running',progress:{message:'Importing DT2 · preserving millisecond timestamps',completed:2,total:15,rows:50000}};
      value={preparation};
    }else if(url.pathname===`/api/runs/${labId}/pause`){lab.status='pausing';value=lab;}
    else if(url.pathname===`/api/runs/${labId}/resume`){lab.status='queued';value=lab;}
    else return route.fulfill({status:404,contentType:'application/json',body:JSON.stringify({detail:'Unexpected fixture request '+url.pathname})});
    return route.fulfill({contentType:'application/json',body:JSON.stringify(value)});
  });
  const screenshot=async name=>{
    if(!process.env.DEER_UI_SCREENSHOTS)return;
    fs.mkdirSync(process.env.DEER_UI_SCREENSHOTS,{recursive:true});
    await page.locator('#revision-lab-panel').screenshot({path:path.join(process.env.DEER_UI_SCREENSHOTS,name+'.png')});
  };
  const refresh=async()=>{await page.evaluate(()=>window.dispatchEvent(new Event('focus')));};
  await page.goto('http://127.0.0.1:8765/overnight.html');
  await page.locator('#lab-start:not([disabled])').waitFor();
  await page.locator('.lab-design summary').click();
  assert.match(await page.locator('#lab-stages').innerText(),/140 features · 6 classes/);
  await screenshot('next_tests_desktop_ready');
  await page.locator('#lab-start').click();
  await page.getByText('Importing DT2 · preserving millisecond timestamps',{exact:true}).waitFor();
  assert.equal(await page.locator('#lab-start').isDisabled(),true);
  assert.equal(requests.filter(r=>r.path==='/api/revision-lab/start').length,1);
  preparation={id:'prep',status:'completed',dataset_id:'1'.repeat(32)};
  lab={id:labId,kind:'revision_lab',status:'running',dataset_id:'1'.repeat(32),created_at:'2026-12-12T20:00:00Z',result:{stages:JSON.parse(JSON.stringify(stages))},progress:{message:'xgboost: outer fold 4, trial 16/24',completed:3.5,total:7}};
  lab.result.stages[0].status='completed';lab.result.stages[0].report_html='stages/local/publication/report.html';lab.result.stages[1].status='running';
  await refresh();await page.getByText('xgboost: outer fold 4, trial 16/24',{exact:true}).waitFor();
  await screenshot('next_tests_desktop_running');
  await page.locator('#lab-pause').click();await page.getByText('Pause requested; finishing this fold',{exact:true}).waitFor();
  assert.equal(parent.status,'completed');assert.equal(child.status,'running');
  lab.status='paused';await refresh();await page.locator('#lab-resume:visible').waitFor();
  await page.locator('#lab-resume').click();await page.getByText('Next tests are queued',{exact:true}).waitFor();
  lab.status='completed';lab.result.stages.forEach(s=>{s.status='completed';s.report_html=`stages/${s.id}/publication/report.html`;});
  lab.result.next_tests_packet={report_html:'next_tests/index.html',per_class_csv:'next_tests/per_class.csv',comparisons_json:'next_tests/paired_comparisons.json'};
  await refresh();await page.getByText('All seven tests are complete',{exact:true}).waitFor();
  assert.equal(await page.getByRole('link',{name:'Open the seven-test comparison ↗'}).getAttribute('href'),`/api/runs/${labId}/view/next_tests/index.html`);
  await page.setViewportSize({width:390,height:844});
  await screenshot('next_tests_mobile_complete');
  const overflow=await page.evaluate(()=>document.documentElement.scrollWidth>window.innerWidth);
  assert.equal(overflow,false,'Mobile layout must not scroll horizontally');
  assert.deepEqual(errors,[]);
  assert.equal(requests.filter(r=>r.path===`/api/runs/${parentId}/cancel`||r.path===`/api/runs/${childId}/cancel`).length,0);
  console.log('PASS real browser: fixed plan, background import, fold/trial status, isolated pause/resume, report links and mobile width');
})().catch(error=>{console.error(error);process.exitCode=1;}).finally(async()=>{if(browser)await browser.close();});
