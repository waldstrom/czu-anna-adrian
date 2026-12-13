/* Dependency-free interaction contract for overnight.js.
 * This executes the actual client against a small DOM/fetch adapter. It does
 * not establish browser rendering; overnight_browser_flow.cjs covers that.
 */
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const vm=require('node:vm');
const root=path.resolve(__dirname,'..');
const html=fs.readFileSync(path.join(root,'validation_studio/static/overnight.html'),'utf8');
const script=fs.readFileSync(path.join(root,'validation_studio/static/overnight.js'),'utf8');
const studyId='a'.repeat(32),runId='b'.repeat(32),oldId='c'.repeat(32),childId='e'.repeat(32),labId='f'.repeat(32),revisionId='1'.repeat(32);
const clone=value=>JSON.parse(JSON.stringify(value));
const study={id:studyId,filename:'XGB_all_logger.csv',demo:false,created_at:'2026-12-11T18:00:00Z'};
const stages=[{id:'primary',label:'Primary 1-second validation',reason:'Independent animal validation.',required:true,status:'pending'},{id:'no_mag',label:'Remove magnetometer',reason:'Sensor contribution.',required:true,status:'pending'}];
const run=(status='running')=>({id:runId,dataset_id:studyId,filename:study.filename,kind:'overnight',status,created_at:'2026-12-11T19:00:00Z',result:{kind:'overnight',stages:clone(stages)},progress:{completed:0,total:2,message:'Starting the primary analysis'}});
const nextRun=(status='queued')=>({id:labId,dataset_id:revisionId,filename:'Revised continuous recordings.csv',kind:'revision_lab',status,created_at:'2026-12-12T20:00:00Z',result:{kind:'revision_lab',stages:['local','context','motion','weighted','rare-phase','pooled','raw-motion'].map((id,i)=>({id,label:id,features:[49,104,140,140,140,140,140][i],classes:i===5?6:7,status:'pending'}))},progress:{message:'Queued after the current worker',completed:0,total:6}});
const fixture=extra=>({datasets:[clone(study),{id:'d'.repeat(32),filename:'Synthetic',demo:true,created_at:'2026-12-11T20:00:00Z'}],runs:[],default_hours:12,threads:16,study_available:true,plan:{ok:true,stages:clone(stages),assumptions:['Reconstructed times are disclosed.']},...extra});
const settle=async()=>{for(let i=0;i<30;i++)await new Promise(resolve=>setImmediate(resolve));};

async function load(f,query='') {
  const elements={},events={},requests=[];
  for(const match of html.matchAll(/\bid="([^"]+)"/g))elements[match[1]]={id:match[1],innerHTML:'',textContent:'',hidden:false,disabled:false,dataset:{},value:match[1]==='hours'?'12':'',listeners:{},focus(){this.focused=true;},click(){this.clicked=true;},addEventListener(name,fn){this.listeners[name]=fn;},closest(){return this;}};
  elements.primary.dataset.action='start';elements.stop.dataset.action='pause';
  elements['choose-file'].dataset.action='upload';elements['new-run'].dataset.action='new-run';
  for(const action of ['add','pause','resume','cancel'])elements['temporal-'+action].dataset.action='temporal-'+action;
  for(const action of ['start','pause','resume','cancel','upload'])elements['lab-'+action].dataset.action='lab-'+action;
  const document={getElementById:id=>{assert(elements[id],`Missing HTML element: ${id}`);return elements[id];},addEventListener:(name,fn)=>events[name]=fn};
  const context={document,URLSearchParams,FormData,Date,console,location:{search:query},history:{replaceState(){}},setTimeout:()=>1,clearTimeout:()=>{},addEventListener(name,fn){events['window:'+name]=fn;}};
  context.window=context;
  context.fetch=async(url,options={})=>{
    const method=options.method||'GET',body=typeof options.body==='string'?JSON.parse(options.body):options.body;
    requests.push({url,method,body,headers:options.headers});
    let value,status=200;
    if(url==='/api/bootstrap'){value={session_token:'session',service:{instance_id:'test-instance',version:'test'}};if(f.bootstrapError){status=500;value={detail:'Bootstrap failure'};}}
    else if(url==='/api/overnight')value={...f,active_run:f.runs.find(r=>['running','queued','pausing'].includes(r.status))||null};
    else if(url==='/api/revision-lab')value={source:f.labSource||{available:true,source_kind:'repository_revision',file_count:15,total_bytes:600000000},run:f.lab||null,preparation:f.preparation||null};
    else if(url==='/api/revision-lab/start'){
      if(f.labStartError){status=409;value={detail:f.labStartError};}
      else if(f.preparationOnStart){f.preparation={id:'prep',status:'running',progress:{stage:'import',message:'Importing DT2',completed:2,total:15,rows:50000}};value={preparation:f.preparation};}
      else{f.lab=f.lab?.compatibility?.can_create_new?nextRun():f.lab||nextRun();value={run:f.lab};}
    }
    else if(url==='/api/revision-data/upload'){f.preparation={id:'upload-prep',status:'running',progress:{stage:'import',message:'Auditing uploaded recordings',completed:1,total:15}};value={preparation:f.preparation};}
    else if(url===`/api/runs/${labId}/pause`){f.lab.status='pausing';value=f.lab;}
    else if(url===`/api/runs/${labId}/resume`){f.lab.status='queued';value=f.lab;}
    else if(url===`/api/runs/${labId}/cancel`){f.lab.status='cancelled';value=f.lab;}
    else if(url===`/api/datasets/${studyId}/overnight-plan`)value=f.plan;
    else if(url==='/api/study-data/import'){f.datasets=[clone(study)];value=study;}
    else if(url==='/api/overnight/start'){
      if(f.startError){status=409;value={detail:f.startError};}
      else{value=run(f.runs.some(r=>r.status==='running')?'queued':'running');f.runs=[value,...f.runs];}
    }
    else if(url===`/api/runs/${runId}/resume`){f.runs.find(r=>r.id===runId).status='running';value=f.runs.find(r=>r.id===runId);}
    else if(url===`/api/runs/${runId}/finish-without-10hz`){value=f.runs.find(r=>r.id===runId);value.status='running';value.operation='finish_without_10hz';}
    else if(url===`/api/runs/${runId}/pause`){f.runs.find(r=>r.id===runId).status='pausing';value=f.runs.find(r=>r.id===runId);}
    else if(url===`/api/runs/${runId}/multitemporal`){
      if(method==='POST'){f.child=f.child||{id:childId,parent_run_id:runId,kind:'multitemporal',status:'waiting',progress:{message:'Waiting for every overnight stage.'}};value=f.child;}
      else value={run:f.child||null};
    }
    else if(url===`/api/runs/${childId}/pause`){f.child.status='paused';value=f.child;}
    else if(url===`/api/runs/${childId}/resume`){f.child.status='waiting';value=f.child;}
    else if(url===`/api/runs/${childId}/cancel`){f.child.status='cancelled';value=f.child;}
    else if(url.startsWith('/api/runs/')){value=f.runs.find(r=>url===`/api/runs/${r.id}`);if(!value)throw Error('Unknown run route '+url);}
    else throw Error('Unexpected API request: '+url);
    return {ok:status===200,status,json:async()=>clone(value)};
  };
  vm.createContext(context);vm.runInContext(script,context,{filename:'overnight.js'});await settle();
  const click=async id=>{const element=elements[id];assert(element,`Unknown button ${id}`);events.click({target:element});await settle();};
  const focus=async()=>{events['window:focus']();await settle();};
  return {f,context,elements,requests,click,focus,state:()=>context.OvernightStudio.getState()};
}

(async()=>{
  const checks=[];const pass=name=>{checks.push(name);console.log('PASS',name);};
  const fresh=await load(fixture());
  assert.equal(fresh.state().busy,null);assert.equal(fresh.state().dataset.id,studyId);
  assert.match(fresh.elements.primary.innerHTML,/Start overnight revision/);
  assert.equal(fresh.requests.filter(r=>r.url==='/api/overnight/start').length,0);
  await fresh.click('primary');assert.equal(fresh.state().run.status,'running');
  assert.deepEqual(fresh.requests.find(r=>r.url==='/api/overnight/start').body,{dataset_id:studyId,hours:12});
  await fresh.click('primary');assert.equal(fresh.requests.filter(r=>r.url==='/api/overnight/start').length,1);
  await fresh.click('stop');assert.equal(fresh.state().run.status,'pausing');
  assert.equal(fresh.requests.filter(r=>r.url.endsWith('/cancel')).length,0);
  assert(fresh.requests.filter(r=>r.method==='POST').every(r=>r.headers['x-studio-token']==='session'));
  pass('Actual data auto-selected; one start; CSRF preserved; soft pause without cancellation');

  const extra=await load(fixture({runs:[run('running')]}));
  assert.equal(extra.elements['temporal-add'].disabled,false);
  await extra.click('temporal-add');
  assert.equal(extra.state().child.status,'waiting');
  assert.equal(extra.state().run.status,'running');
  assert.match(extra.elements['temporal-progress'].innerHTML,/Waiting for overnight completion/);
  await extra.click('temporal-add');
  assert.equal(extra.requests.filter(r=>r.url.endsWith('/multitemporal')&&r.method==='POST').length,1);
  await extra.click('temporal-pause');assert.equal(extra.state().child.status,'paused');
  await extra.click('temporal-resume');assert.equal(extra.state().child.status,'waiting');
  await extra.click('temporal-cancel');assert.equal(extra.state().child.status,'cancelled');
  assert.equal(extra.state().run.status,'running');
  assert.equal(extra.requests.filter(r=>r.url===`/api/runs/${runId}/cancel`).length,0);
  assert(html.indexOf('id="temporal-panel"')>html.indexOf('id="primary"'));
  pass('Optional context test queues once below overnight controls; child controls never alter its parent');

  const empty=await load(fixture({datasets:[]}));await empty.click('primary');
  assert.equal(empty.state().run.status,'running');assert.equal(empty.requests.filter(r=>r.url==='/api/study-data/import').length,1);
  pass('First launch imports repository data and runs without another scientific choice');

  const legacy={id:oldId,kind:'single',status:'running',filename:'Existing work'};
  const queued=await load(fixture({runs:[legacy]}));
  assert.equal(queued.elements.primary.disabled,false);assert.match(queued.elements.primary.innerHTML,/Queue overnight after current run/);
  await queued.click('primary');assert.equal(queued.state().run.status,'queued');
  assert.equal(queued.f.runs.find(r=>r.id===oldId).status,'running');
  assert.equal(queued.requests.filter(r=>r.url.endsWith('/cancel')).length,0);
  pass('Legacy work continues while the overnight run is queued behind it');

  const saved=run('interrupted');saved.result.stages[0]={...saved.result.stages[0],status:'completed',report_html:'stages/primary/publication/report.html'};
  saved.result.revision_packet={report_html:'revision_packet/brief.html',manuscript_md:'revision_packet/manuscript.md'};
  const resumed=await load(fixture({runs:[saved]}));assert.match(resumed.elements.primary.innerHTML,/Resume overnight/);
  assert.equal(resumed.requests.filter(r=>r.url.endsWith('/overnight-plan')).length,0);
  assert.match(resumed.elements.stages.innerHTML,/\/view\/stages\/primary\/publication\/report\.html/);
  assert.match(resumed.elements.outputs.innerHTML,/Partial|partial/);
  await resumed.click('primary');assert.equal(resumed.state().run.status,'running');
  assert.equal(resumed.requests.filter(r=>r.url==='/api/overnight/start').length,0);
  assert.match(resumed.elements.outputs.innerHTML,/\/view\/revision_packet\/brief\.html/);
  assert.doesNotMatch(resumed.elements.outputs.innerHTML,/href="[^\"]+\/download"/);
  pass('Resume retains the frozen run and completed evidence stays accessible during work');

  const failedLast=run('failed');
  failedLast.ten_hz_retirement={available:true,eligible:true,already_withdrawn:false};
  failedLast.result.stages=[...Array.from({length:8},(_,i)=>({id:'retained-'+i,label:'Saved analysis '+i,status:'completed',required:i<5})),
    {id:'window-0p1s',label:'0.1-second output intervals',status:'failed',required:false,error:'PermissionError: WinError 5'}];
  const recovered=await load(fixture({runs:[failedLast]}));
  assert.match(recovered.elements.primary.innerHTML,/Finish without 0.1-second test/);
  assert.equal(recovered.elements.primary.dataset.action,'finish-without-10hz');
  await recovered.click('primary');
  assert.equal(recovered.requests.filter(r=>r.url.endsWith('/finish-without-10hz')).length,1);
  assert.equal(recovered.requests.filter(r=>r.url.endsWith('/resume')||r.url==='/api/overnight/start').length,0);
  await recovered.click('primary');
  assert.equal(recovered.requests.filter(r=>r.url.endsWith('/finish-without-10hz')).length,1);
  pass('Failed final 0.1-second stage offers one report-only completion action without new fitting');

  const incomplete=clone(failedLast);incomplete.status='failed';
  incomplete.ten_hz_retirement={available:true,eligible:false,reason:'Missing: axes-only'};
  const blockedRetirement=await load(fixture({runs:[incomplete]}));
  assert.equal(blockedRetirement.elements.primary.disabled,true);
  assert.match(blockedRetirement.elements['action-help'].textContent,/Missing: axes-only/);
  await blockedRetirement.click('primary');
  assert.equal(blockedRetirement.requests.filter(r=>r.url.endsWith('/finish-without-10hz')).length,0);
  pass('Missing retained analyses cannot be silently skipped to finish a revision');

  const retired=clone(failedLast);retired.status='completed';
  retired.operation='finish_without_10hz';
  retired.ten_hz_retirement.already_withdrawn=true;retired.result.scope_amendment={kind:'withdraw_0p1s_output'};
  retired.result.stages[8]={...retired.result.stages[8],status:'withdrawn',withdrawal_reason:'Study-team decision; original evidence preserved.'};
  const finishedRetirement=await load(fixture({runs:[retired]}));
  assert.equal(finishedRetirement.elements['progress-count'].textContent,'8 / 8 stages complete · 1 withdrawn');
  assert.match(finishedRetirement.elements.stages.innerHTML,/Withdrawn/);
  assert.doesNotMatch(finishedRetirement.elements.stages.innerHTML,/PermissionError/);
  assert.match(finishedRetirement.elements.outputs.innerHTML,/eight retained analyses and reports are complete/);
  assert.equal(finishedRetirement.elements['outputs-status'].textContent,'Package ready');
  assert.equal(finishedRetirement.elements['run-title'].textContent,'The revision package is ready');
  assert.doesNotMatch(script,/then 0\.1-second epochs if time remains/);
  pass('Retired output step remains visible without counting as a completed analysis or a live error');

  const finishing=clone(retired);finishing.status='running';
  finishing.progress={stage:'sensor_comparisons',completed:1.25,total:3,message:'Sensor comparison 2 / 3: no-VeDBA; bootstrap 250 / 1000'};
  finishing.result.revision_packet={report_html:'revision/index.html'};
  const waitingChild={id:childId,parent_run_id:runId,kind:'multitemporal',status:'waiting',progress:{message:'Resume or finish the selected overnight run.'}};
  const comparisons=await load(fixture({runs:[finishing],child:waitingChild}));
  assert.equal(comparisons.elements['run-title'].textContent,'Finishing the revision package');
  assert.match(comparisons.elements.primary.innerHTML,/Finishing saved reports/);
  assert.equal(comparisons.elements['progress-title'].textContent,'Comparing saved predictions');
  assert.equal(comparisons.elements['progress-count'].textContent,'8 / 8 analyses complete · 1 withdrawn · package pending');
  assert.equal(comparisons.elements['progress-message'].textContent,finishing.progress.message);
  assert.equal(comparisons.elements.progress.value,1.25/3);
  assert.equal(comparisons.elements.progress.ariaLabel,'Current report-completion step progress');
  assert.equal(comparisons.elements['outputs-status'].textContent,'Completing revision package');
  assert.match(comparisons.elements.outputs.innerHTML,/All requested analyses are saved/);
  assert.doesNotMatch(comparisons.elements.outputs.innerHTML,/Unfinished stages|href="[^\"]+\/download"/);
  assert.match(comparisons.elements.outputs.innerHTML,/\/view\/revision\/index.html/);
  assert.match(comparisons.elements['temporal-progress'].innerHTML,/Waiting for the saved comparisons and final revision package/);
  assert.equal(comparisons.state().child.status,'waiting');
  await comparisons.click('primary');
  assert.equal(comparisons.requests.filter(r=>r.method==='POST').length,0);
  pass('Eight completed analyses remain distinct from final comparisons, package completion and child release');

  assert.equal(comparisons.elements.stop.textContent,'Pause after the current step');
  await comparisons.click('stop');
  assert.equal(comparisons.state().run.status,'pausing');
  assert.match(comparisons.elements.primary.innerHTML,/Pausing after the current step/);
  assert.equal(comparisons.elements.stop.textContent,'Pause requested; finishing this step');
  assert.equal(comparisons.elements['progress-title'].textContent,'Pausing report completion');
  assert.match(comparisons.elements.notice.textContent,/next safe checkpoint/);
  assert.doesNotMatch(comparisons.elements.notice.textContent,/current fold/);
  assert.equal(comparisons.requests.filter(r=>r.url.endsWith('/pause')).length,1);
  assert.equal(comparisons.state().child.status,'waiting');
  pass('Report-only pause describes a saved-work checkpoint instead of an additional model fold');

  for(const [stage,title] of [['verifying','Checking saved evidence'],['reporting','Checking stage reports'],['revision_packet','Writing the revision package']]){
    const current=clone(finishing);current.status='running';current.progress={stage,completed:0,total:stage==='revision_packet'?1:8,message:'Current report phase: '+stage};
    const page=await load(fixture({runs:[current]}));
    assert.equal(page.elements['progress-title'].textContent,title);
    assert.equal(page.elements.progress.value,0);
    assert.equal(page.elements['outputs-status'].textContent,'Completing revision package');
    assert.doesNotMatch(page.elements['progress-count'].textContent,/package ready/i);
  }
  const queuedReports=clone(finishing);queuedReports.status='queued';
  const queuedCompletion=await load(fixture({runs:[queuedReports]}));
  assert.equal(queuedCompletion.elements['run-title'].textContent,'Report completion is queued');
  assert.equal(queuedCompletion.elements['progress-title'].textContent,'Report completion queued');
  assert.match(queuedCompletion.elements['action-help'].textContent,/will start when the worker is free/);
  pass('Verification, report writing and queued completion have explicit phase labels without claiming readiness');

  const invalid=await load(fixture({plan:{ok:false,stages,errors:['Animal IDs are missing.']}}));
  assert.equal(invalid.elements.primary.disabled,true);assert.match(invalid.elements['plan-warning'].innerHTML,/Animal IDs are missing/);
  await invalid.click('primary');assert.equal(invalid.requests.filter(r=>r.url==='/api/overnight/start').length,0);
  pass('Invalid preflight blocks model fitting and states the specific reason');

  const rejected=await load(fixture({startError:'Worker already active.'}));await rejected.click('primary');
  assert.equal(rejected.state().run,null);assert.match(rejected.elements.error.innerHTML,/Worker already active/);
  pass('Backend rejection stays an error and never becomes a successful run');

  const nofile=await load(fixture({datasets:[],study_available:false}));
  assert.match(nofile.elements.primary.innerHTML,/Choose the study CSV or ZIP/);assert.equal(nofile.elements.primary.dataset.action,'upload');
  await nofile.click('primary');assert.equal(nofile.elements['dataset-file'].clicked,true);
  pass('Missing source archive requests a study file without selecting synthetic data');

  const fail=await load(fixture({bootstrapError:true}));assert.match(fail.elements.error.innerHTML,/Bootstrap failure/);
  assert.match(fail.elements.primary.innerHTML,/Reconnect/);assert.equal(fail.state().busy,null);
  const stale=await load(fixture(),'?studio_instance=wrong');assert.match(stale.elements.error.innerHTML,/another Studio instance/);
  assert.equal(stale.requests.filter(r=>r.url==='/api/overnight').length,0);
  pass('Bootstrap failures recover visibly; launcher-instance mismatch prevents wrong-workspace actions');

  const malicious=fixture();malicious.datasets[0].filename='<img src=x onerror=alert(1)>';
  malicious.plan.errors=['<script>bad()</script>'];malicious.plan.ok=false;
  const escaped=await load(malicious);assert.match(escaped.elements.source.innerHTML,/&lt;img/);assert.doesNotMatch(escaped.elements.source.innerHTML,/<img/);
  assert.match(escaped.elements['plan-warning'].innerHTML,/&lt;script&gt;/);
  pass('Imported filenames and backend messages are escaped before rendering');

  const labPage=await load(fixture({runs:[run('completed')],child:{id:childId,parent_run_id:runId,kind:'multitemporal',status:'running',progress:{message:'xgboost: outer fold 4, trial 16/20'}}}));
  assert.equal(labPage.elements['lab-start'].disabled,false);
  assert.match(labPage.elements['lab-stages'].innerHTML,/49 features · 7 classes/);
  assert.match(labPage.elements['lab-stages'].innerHTML,/140 features · 6 classes/);
  assert.match(labPage.elements['lab-stages'].innerHTML,/0.25-second training offsets/);
  assert.match(labPage.elements['lab-stages'].innerHTML,/six-class space/);
  await labPage.click('lab-start');
  assert.equal(labPage.state().lab.status,'queued');
  assert.deepEqual(labPage.requests.find(r=>r.url==='/api/revision-lab/start').body,{parent_run_id:runId});
  assert.equal(labPage.state().run.status,'completed');assert.equal(labPage.state().child.status,'running');
  await labPage.click('lab-start');assert.equal(labPage.requests.filter(r=>r.url==='/api/revision-lab/start').length,1);
  await labPage.click('lab-pause');assert.equal(labPage.state().lab.status,'pausing');
  labPage.f.lab.status='paused';await labPage.focus();await labPage.click('lab-resume');assert.equal(labPage.state().lab.status,'queued');
  await labPage.click('lab-cancel');assert.equal(labPage.state().lab.status,'cancelled');
  assert.equal(labPage.requests.filter(r=>r.url===`/api/runs/${runId}/cancel`||r.url===`/api/runs/${childId}/cancel`).length,0);
  assert(labPage.requests.filter(r=>r.method==='POST').every(r=>r.headers['x-studio-token']==='session'));
  assert(html.indexOf('id="revision-lab-panel"')>html.indexOf('id="temporal-panel"'));
  pass('Seven fixed next tests queue once; class spaces are explicit and pause/resume/stop affect only the new run');

  const preparing=await load(fixture({preparationOnStart:true}));await preparing.click('lab-start');
  assert.equal(preparing.state().lab,null);assert.equal(preparing.state().labPreparation.status,'running');
  assert.match(preparing.elements['lab-start'].innerHTML,/Preparing the revised recordings/);
  assert.equal(preparing.elements['lab-progress-message'].textContent,'Importing DT2');
  assert.equal(preparing.elements['lab-progress'].value,2/15);
  assert.equal(preparing.elements['lab-start'].disabled,true);assert.equal(preparing.elements['lab-upload'].disabled,true);
  await preparing.click('lab-start');assert.equal(preparing.requests.filter(r=>r.url==='/api/revision-lab/start').length,1);
  pass('Background preparation has honest import progress and prevents duplicate starts or uploads');

  const cachedSource=await load(fixture({labSource:{available:true,source_kind:'repository_revision',dataset_id:revisionId,file_count:15},preparation:{id:'old-prep',status:'completed',source_kind:'repository_revision',dataset_id:revisionId}}));
  await cachedSource.click('lab-start');
  assert.deepEqual(cachedSource.requests.find(r=>r.url==='/api/revision-lab/start').body,{});
  pass('Repository start verifies the current raw source rather than pinning a cached dataset ID');

  const uploaded=await load(fixture({labSource:{available:false,message:'No revised source'}}));
  assert.equal(uploaded.elements['lab-start'].dataset.action,'lab-upload');
  await uploaded.click('lab-start');assert.equal(uploaded.elements['revision-files'].clicked,true);
  uploaded.elements['revision-files'].listeners.change({target:{files:[new Blob(['data']),new Blob(['mapping'])]}});await settle();
  const uploadRequest=uploaded.requests.find(r=>r.url==='/api/revision-data/upload');
  assert(uploadRequest);assert.equal(uploadRequest.body.getAll('files').length,2);
  assert.equal(uploaded.requests.filter(r=>r.url==='/api/revision-lab/start').length,0);
  uploaded.f.preparation={id:'upload-prep',status:'completed',dataset_id:revisionId,progress:{message:'Data audit complete'}};
  uploaded.f.labSource={available:true,source_kind:'uploaded_revision',dataset_id:revisionId,file_count:15};
  await uploaded.focus();assert.equal(uploaded.state().labDatasetId,revisionId);
  await uploaded.click('lab-start');assert.deepEqual(uploaded.requests.find(r=>r.url==='/api/revision-lab/start').body,{dataset_id:revisionId});
  pass('Multipart TXT/workbook import stays separate from fitting and the audited uploaded dataset is selected for the fixed tests');

  const labSaved=nextRun('paused');labSaved.result.stages[0].status='completed';labSaved.result.stages[0].report_html='stages/local/publication/report.html';
  labSaved.result.next_tests_packet={report_html:'next_tests/index.html',per_class_csv:'next_tests/per_class.csv',per_animal_csv:'next_tests/per_animal.csv',comparisons_json:'next_tests/paired_comparisons.json'};
  labSaved.progress={message:'xgboost: outer fold 4, trial 16/24',completed:3.5,total:7};
  const labEvidence=await load(fixture({lab:labSaved}));
  assert.match(labEvidence.elements['lab-stages'].innerHTML,/\/view\/stages\/local\/publication\/report.html/);
  assert.match(labEvidence.elements['lab-outputs'].innerHTML,/\/view\/next_tests\/index.html/);
  assert.match(labEvidence.elements['lab-outputs'].innerHTML,/\/files\/next_tests\/per_class.csv/);
  assert.match(labEvidence.elements['lab-outputs'].innerHTML,/\/download/);
  assert.equal(labEvidence.elements['lab-progress-message'].textContent,'xgboost: outer fold 4, trial 16/24');
  assert.equal(labEvidence.elements['lab-progress-count'].textContent,'1 / 7 stages complete');
  assert.equal(labEvidence.elements['lab-resume'].hidden,false);
  pass('Saved next-test stages, per-class results and fold/trial progress remain visible on pause');

  const incompatible=nextRun('paused');incompatible.id='2'.repeat(32);
  incompatible.compatibility={compatible:false,can_create_new:true,reason:'The numerical analysis version changed. Earlier files remain saved.'};
  incompatible.result.stages[0].status='completed';incompatible.result.stages[0].report_html='stages/local/publication/report.html';
  const updatedLab=await load(fixture({lab:incompatible}));
  assert.equal(updatedLab.elements['lab-start'].disabled,false);
  assert.match(updatedLab.elements['lab-start'].innerHTML,/Prepare new compatible tests/);
  assert.equal(updatedLab.elements['lab-resume'].disabled,true);
  assert.match(updatedLab.elements['lab-help'].textContent,/numerical analysis version changed/);
  assert(updatedLab.elements['lab-stages'].innerHTML.includes(`/api/runs/${incompatible.id}/view/stages/local/publication/report.html`));
  await updatedLab.click('lab-resume');assert.equal(updatedLab.requests.filter(r=>r.url.endsWith('/resume')).length,0);
  await updatedLab.click('lab-start');assert.equal(updatedLab.state().lab.id,labId);assert.equal(updatedLab.state().lab.status,'queued');
  pass('An incompatible saved sequence exposes preserved reports and one enabled new-test action instead of a rejected resume');

  const labRejected=await load(fixture({labStartError:'<img src=x onerror=bad()> source changed'}));await labRejected.click('lab-start');
  assert.equal(labRejected.state().lab,null);assert.equal(labRejected.state().error,'');
  assert.equal(labRejected.elements['lab-error'].textContent,'<img src=x onerror=bad()> source changed');
  assert.equal(labRejected.elements['lab-start'].disabled,false);
  const revisionsOnly=await load(fixture({datasets:[{id:revisionId,filename:'Revised.csv',profile:{profile_id:'red-deer-continuous-revision-v1'}}]}));
  assert.equal(revisionsOnly.state().dataset,null);
  assert.equal(revisionsOnly.requests.filter(r=>r.url.includes(`/api/datasets/${revisionId}/overnight-plan`)).length,0);
  pass('Next-test errors remain local and inert; revised input never silently replaces the original overnight dataset');

  // Exercise the advanced workspace's actual selection handler in isolation.
  // An overnight result must redirect before any legacy state/renderer is used.
  const advanced=fs.readFileSync(path.join(root,'validation_studio/static/app.js'),'utf8');
  const countHelper=advanced.slice(advanced.indexOf('  function compactCount('),advanced.indexOf('  const score ='));
  const confusionRenderer=advanced.slice(advanced.indexOf('  function renderConfusion('),advanced.indexOf('  function delta('));
  const formatting=advanced.split('\n').filter(line=>['const esc =','const numeric =','const fmt =','const modelLabel =','const asList ='].some(token=>line.includes(token))).join('\n');
  const chartContext={};vm.createContext(chartContext);vm.runInContext(formatting+'\n'+countHelper+'\n'+confusionRenderer,chartContext);
  for(const [input,expected] of [[36,'36'],[41236,'41.2K'],[999999,'1.0M'],[1234567,'1.2M'],[null,'—']])assert.equal(chartContext.compactCount(input),expected);
  const exactConfusion={labels:['Running','Trotting'],matrix:[[41236,17],[999,2000000]]};
  const svg=chartContext.renderConfusion(exactConfusion,'xgboost');
  assert.match(svg,/>41\.2K<\/text>/);assert.match(svg,/>2\.0M<\/text>/);
  assert(svg.includes(Number(41236).toLocaleString()),'Tooltip must retain the exact localized count');
  assert.equal(exactConfusion.matrix[0][0],41236);
  pass('Advanced confusion labels use compact K/M counts; exact tooltips and input counts are retained');
  const declarations=advanced.split('\n').filter(line=>line.includes('const overnightRun =')||line.includes('function redirectOvernightRun(')||line.includes('async function openRun(')).join('\n');
  assert.equal(declarations.split('\n').length,3);
  const routed=[],routingContext={api:async()=>({id:runId,kind:'overnight',status:'completed'}),safeId:encodeURIComponent,
    window:{location:{assign:url=>routed.push(url)}},state:new Proxy({},{set(){throw Error('Legacy run state must not receive overnight results');}}),message:text=>{throw Error(text);}};
  vm.createContext(routingContext);vm.runInContext(declarations,routingContext);
  await routingContext.openRun(runId);
  assert.deepEqual(routed,[`/overnight.html?run=${runId}`]);
  assert(advanced.includes('state.history.filter(run=>completedRun(run)&&!overnightRun(run))'),'The legacy manuscript picker must omit the incompatible overnight schema.');
  assert(advanced.includes('if(redirectOvernightRun(state.run))return;'),'Restored overnight runs must route before legacy rendering.');
  pass('Advanced run selection redirects overnight evidence before legacy state or manuscript rendering');
  console.log(JSON.stringify({passed:checks.length,checks},null,2));
})().catch(error=>{console.error(error);process.exitCode=1;});
