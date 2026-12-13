/* Execute the actual workbench client against a small DOM/fetch adapter.
 * This verifies interactions and rendered content, not browser pixel layout.
 * workbench_browser_flow.py supplies the real-browser version when available.
 */
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),crypto=require('node:crypto');
const root=path.resolve(__dirname,'..');
const html=fs.readFileSync(path.join(root,'validation_studio/static/overnight.html'),'utf8');
const script=fs.readFileSync(path.join(root,'validation_studio/static/workbench.js'),'utf8');
const clone=x=>JSON.parse(JSON.stringify(x));
const decode=s=>String(s).replace(/&quot;/g,'"').replace(/&#39;/g,"'").replace(/&lt;/g,'<').replace(/&gt;/g,'>').replace(/&amp;/g,'&');
const dataName=s=>s.replace(/-([a-z])/g,(_,c)=>c.toUpperCase());
class Element{
  constructor(tag,attrs={},document=null){this.tagName=tag.toUpperCase();this.attrs=attrs;this.document=document;this.children=[];this.parentElement=null;this.listeners={};this._html='';this._text='';this.dataset={};this.disabled='disabled'in attrs;this.hidden='hidden'in attrs;this.checked='checked'in attrs;this.open='open'in attrs;this._value=attrs.value??null;for(const[k,v]of Object.entries(attrs))if(k.startsWith('data-'))this.dataset[dataName(k.slice(5))]=decode(v);this.id=attrs.id||'';this.className=attrs.class||'';this.classList={toggle:(c,on)=>{const a=new Set(this.className.split(/\s+/));if(on)a.add(c);else a.delete(c);this.className=[...a].join(' ');},add:c=>{this.className+=' '+c;}};}
  set innerHTML(v){this._html=String(v);this._text='';this.children=[];parse(this._html,this,this.document);}
  get innerHTML(){return this._html;}
  set textContent(v){this._text=String(v);this._html=String(v);this.children=[];}
  get textContent(){return decode(this._text+this.children.map(c=>c.textContent).join(''));}
  get firstElementChild(){return this.children[0]||null;}
  get offsetHeight(){return 20;}
  get scrollHeight(){return this.children.length*20;}
  get clientHeight(){return Math.min(200,this.scrollHeight);}
  remove(){if(this.parentElement)this.parentElement.children=this.parentElement.children.filter(c=>c!==this);}
  insertAdjacentHTML(position,markup){assert.equal(position,'beforeend');parse(markup,this,this.document);}
  set src(v){this.attrs.src=String(v);this.srcWrites=(this.srcWrites||0)+1;}
  get src(){return this.attrs.src||'';}
  set value(v){this._value=String(v);}
  get value(){if(this._value!==null)return this._value;if(this.tagName==='SELECT'){const o=this.children.find(c=>'selected'in c.attrs)||this.children[0];return o?.value||'';}if(this.tagName==='TEXTAREA')return this.textContent;return this.attrs.value||'';}
  setAttribute(k,v){this.attrs[k]=String(v);if(k==='open')this.open=true;if(k==='class')this.className=v;}
  removeAttribute(k){delete this.attrs[k];}
  getAttribute(k){if(k==='class')return this.className;if(k==='open')return this.open?'':null;return this.attrs[k]??null;}
  addEventListener(k,fn){this.listeners[k]=fn;}
  closest(selector){for(let n=this;n;n=n.parentElement)if(matches(n,selector))return n;return null;}
  querySelectorAll(selector){const out=[];function visit(n){for(const c of n.children){if(matches(c,selector))out.push(c);visit(c);}}visit(this);return out;}
  querySelector(s){return this.querySelectorAll(s)[0]||null;}
  scrollIntoView(){this.scrolled=true;}
  focus(){this.document.activeElement=this;}
  click(){this.clicked=true;}
}
function matches(el,selector){if(selector.includes(' ')){const parts=selector.trim().split(/\s+/),last=parts.pop();if(!matches(el,last))return false;let n=el.parentElement;for(let i=parts.length-1;i>=0;i--){while(n&&!matches(n,parts[i]))n=n.parentElement;if(!n)return false;n=n.parentElement;}return true;}
  const tag=selector.match(/^[a-z][\w-]*/i);if(tag&&el.tagName!==tag[0].toUpperCase())return false;for(const m of selector.matchAll(/#([\w-]+)/g))if(el.id!==m[1])return false;for(const m of selector.matchAll(/\.([\w-]+)/g))if(!el.className.split(/\s+/).includes(m[1]))return false;
  for(const m of selector.matchAll(/\[([\w-]+)(?:="([^"]*)")?\]/g)){let value=m[1]==='open'?(el.open?'':undefined):m[1].startsWith('data-')?el.dataset[dataName(m[1].slice(5))]:el.attrs[m[1]];if(value===undefined||m[2]!==undefined&&value!==m[2])return false;}return true;}
function parse(markup,parent,document){const stack=[parent],voids=new Set(['INPUT','IMG','LINK','META','BR','HR','AREA','BASE','EMBED','PARAM','SOURCE','TRACK','WBR']);for(const m of markup.matchAll(/<!--[\s\S]*?-->|<![^>]*>|<\/?([a-z][\w-]*)([^>]*)>|([^<]+)/gi)){if(m[3]){stack.at(-1)._text+=m[3];continue;}if(!m[1])continue;const closing=m[0].startsWith('</'),tag=m[1].toUpperCase();if(closing){const i=stack.findLastIndex(x=>x.tagName===tag);if(i>0)stack.splice(i);continue;}const attrs={};for(const a of m[2].matchAll(/([\w:-]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+)))?/g))attrs[a[1]]=decode(a[2]??a[3]??a[4]??'');const el=new Element(tag,attrs,document);el.parentElement=stack.at(-1);stack.at(-1).children.push(el);if(!voids.has(tag)&&!m[0].endsWith('/>'))stack.push(el);}}
function dom(){const d=new Element('DOCUMENT');d.document=d;d.activeElement=null;d.getElementById=id=>d.querySelector('#'+id);d.innerHTML=html;return d;}
const runId='b'.repeat(32),legacyId='c'.repeat(32),dataId='a'.repeat(32),oldId='d'.repeat(32);
const ids=['local','context','motion','weighted','rare-phase','pooled','raw-motion'];
const reviewer=['primary','no-magnetometer','no-vedba','axes-only','temporal-15s','temporal-60s','window-2s','window-3s'];
const catalog=[...ids,...reviewer].map(id=>({id,label:id,description:'Explore held-out behavior evidence.',family:ids.includes(id)?'hypothesis':'reviewer',default_selected:ids.includes(id),requires_continuous:ids.includes(id)}));
const datasets=[{id:dataId,filename:'Revised.csv',created_at:'2026-12-12T22:00:00Z',profile:{profile_id:'red-deer-continuous-revision-v1'}},{id:oldId,filename:'<img src=x onerror="window.pwned=true">.csv',profile:{profile_id:'original'}}];
const fixtureRun=()=>({
 id:runId,kind:'workbench',filename:'Revised.csv',dataset_id:dataId,status:'running',
 created_at:'2026-12-12T23:00:00Z',updated_at:'2026-12-12T23:01:00Z',
 progress:{message:'Screening 3 / 7: motion'},
 plan:{source:{sha256:'1'.repeat(64)},screening:{animal_ids:['DT1','DT5']},options:{trials:24,inner_splits:3},stages:[]},
 result:{workbench_packet:{report_html:'workbench/index.html'},stages:ids.map((id,i)=>({
   id,label:id,features:[49,104,140,140,140,140,140][i],classes:i===5?6:7,
   screening:{status:i<2?'completed':i===2?'running':'pending',artifacts_path:'screening/'+id,
     ...(i<2?{report_html:`screening/${id}/index.html`,result:{
       summary:{outer_folds:1},folds:[{test_animals:['DT1','DT5']}],
       metrics:{xgboost:{pooled:{macro_f1:.61+i*.02,n_windows:8000,
         per_class:[{label:'Running',support:24,recall:.25,precision:.30}]}}}
     }}:{})},
   cv:{status:'pending',artifacts_path:'cv/'+id}
 }))},
 controls:{auto_cv:true,order:[...ids],stages:Object.fromEntries(ids.map(id=>[id,{
   screening:'run',cv:'run',cv_requested:false,decision:'undecided',note:''
 }])),history:[]}
});
const settle=async()=>{for(let i=0;i<35;i++)await new Promise(r=>setImmediate(r));};
async function load(extra={},search=''){
 const d=dom(),requests=[],events={},f={run:null,preparation:null,startError:null,instance:'test-instance',...extra};
 const legacy={id:legacyId,kind:f.legacyKind||'overnight',status:'running',filename:'Original.csv',created_at:'2026-12-11T19:00:00Z',result:{stages:[{id:'no-magnetometer',label:'Remove magnetometer',status:'completed',report_html:'stages/no-magnetometer/publication/report.html'}]}};
 let scheduled;
 const ctx={document:d,URLSearchParams,FormData,Date,console,crypto:{randomUUID:crypto.randomUUID},location:{search,pathname:'/overnight.html'},history:{replaceState(){}},setTimeout:fn=>{scheduled=fn;return 1;},clearTimeout:()=>{},addEventListener:(n,fn)=>events[n]=fn};ctx.window=ctx;
 ctx.fetch=async(url,options={})=>{const body=options.body&&typeof options.body==='string'?JSON.parse(options.body):options.body,method=options.method||'GET';requests.push({url,method,body,headers:options.headers});let value,status=200;
 if(url==='/api/bootstrap')value={session_token:'session',service:{instance_id:f.instance}};
 else if(url==='/api/workbench')value={catalog,datasets,run:f.run,runs:[f.run,f.extraRun].filter(Boolean),legacy_runs:[legacy],source:{available:true,file_count:15,total_bytes:592000000},preparation:f.preparation,defaults:{threads:4,trials:24,inner_splits:3,screening_animal_count:2}};
 else if(url==='/api/workbench/start'){if(f.startError){status=422;value={detail:f.startError};}else {f.preparation={id:'prep',status:'running',progress:{message:'Preparing revised source'}};value={preparation:f.preparation};}}
 else if(url===`/api/runs/${runId}/workbench-control`){const c=f.run.controls,a=body.action;if(['pause','resume','skip'].includes(a))c.stages[body.stage_id][body.phase]={pause:'pause',resume:'run',skip:'skip'}[a];else if(a==='queue_cv')Object.assign(c.stages[body.stage_id],{cv:'run',cv_requested:true});else if(a==='set_auto_cv')c.auto_cv=body.auto_cv;else if(a==='reorder')c.order=body.order;else if(a==='decision')Object.assign(c.stages[body.stage_id],{decision:body.decision,note:body.note});c.history.push({at:'2026-12-12T23:02:00Z',...body});value=f.run;}
 else if(url===`/api/runs/${runId}`)value=f.run;
 else if(f.extraRun&&url===`/api/runs/${f.extraRun.id}`)value=f.extraRun;
 else if(url.startsWith('/api/workbench/activity/')){
   const [,scope,id]=url.match(/activity\/(preparations|runs)\/([a-f0-9]{32})$/);
   const response=f.activity?.[id];
   value=typeof response==='function'?await response():{id,scope,events:[],truncated:false,worker_log:'',...response};
 }
 else if(url===`/api/runs/${legacyId}`)value=legacy;
 else if(url===`/api/runs/${runId}/pause`){f.run.status='pausing';value=f.run;}
 else if(url===`/api/runs/${runId}/resume`){f.run.status='running';value=f.run;}
 else if(url===`/api/runs/${legacyId}/pause`){legacy.status='pausing';value=legacy;}
 else throw Error('Unexpected route '+url);
 return{ok:status===200,status,json:async()=>clone(value)};};
 vm.createContext(ctx);vm.runInContext(script,ctx,{filename:'workbench.js'});await settle();
 const find=s=>{const el=d.querySelector(s);assert(el,'Missing element '+s);return el;};
 const click=async s=>{const el=find(s);assert(!el.disabled,'Disabled button '+s);d.activeElement=el;d.listeners.click({target:el});await settle();};
 const change=async(s,value)=>{const el=find(s);el.value=value;d.activeElement=el;d.listeners.change({target:el});await settle();};
 const focus=async()=>{events.focus();await settle();};
 const poll=async()=>{await scheduled();await settle();};
 return{f,d,ctx,requests,legacy,find,click,change,focus,poll,state:()=>ctx.WorkbenchStudio.getState()};
}
(async()=>{const checks=[],pass=s=>{checks.push(s);console.log('PASS',s);};
 const a=await load();assert(a.state().ready);assert.equal(a.d.querySelectorAll('.wb-experiment').length,7);assert.equal(a.find('#legacy-workflow').open,false);assert.equal(a.find('#wb-start').disabled,false);assert.equal(a.find('#wb-screening-count').value,'2');assert.equal(a.requests.filter(x=>x.method==='POST').length,0);pass('Main-frame catalog loads without starting work; legacy controls remain available');
 await a.click('#wb-start');const starts=a.requests.filter(x=>x.url==='/api/workbench/start');assert.equal(starts.length,1);assert.deepEqual(starts[0].body.experiment_ids,ids);assert(starts[0].body.auto_cv);assert.equal(starts[0].body.screening_animal_count,2);assert.equal(starts[0].headers['x-studio-token'],'session');assert(a.find('#wb-start').disabled);pass('One-click request carries all seven hypotheses, fixed screening cohort and automatic CV');
 a.f.run=fixtureRun();a.f.preparation={id:'prep',status:'completed',run_id:runId,dataset_id:dataId};await a.focus();assert.equal(a.state().run.id,runId);assert.match(a.find('#wb-current-progress').innerHTML,/2 \/ 7/);const initialWrites=a.find('#wb-report-frame').srcWrites;await a.focus();assert.equal(a.find('#wb-report-frame').srcWrites,initialWrites);a.f.run.updated_at='2026-12-12T23:06:00Z';a.f.run.progress.message='Tuning trial 2 of 24';await a.focus();assert.equal(a.find('#wb-report-frame').srcWrites,initialWrites);a.f.run.result.stages[2].screening.completed_folds=1;await a.focus();assert.equal(a.find('#wb-report-frame').srcWrites,initialWrites+1);await a.click('#wb-overview');assert.equal(a.find('#wb-report-frame').srcWrites,initialWrites+2);pass('Overview refreshes only for new evidence; explicit Overview refreshes even the same selected URL');await a.click('[data-experiment="local"] [data-wb-action="report"][data-phase="screening"]');assert.match(a.find('#wb-report-frame').src,/screening\/local\/index.html$/);assert.equal(a.find('#wb-report-frame').hidden,false);assert.equal(a.find('#wb-report-frame').getAttribute('sandbox'),'allow-scripts allow-downloads');assert.match(a.find('#wb-design').innerHTML,/DT1, DT5/);const detailWrites=a.find('#wb-report-frame').srcWrites;a.f.run.result.stages[2].screening.status='completed';await a.focus();assert.equal(a.find('#wb-report-frame').srcWrites,detailWrites);pass('First available detail pages appear in the main frame and remain stable while other evidence arrives');
 await a.click('[data-experiment="weighted"] [data-wb-action="stage-skip"][data-phase="cv"]');assert.equal(a.f.run.controls.stages.weighted.cv,'skip');await a.click('[data-experiment="weighted"] [data-wb-action="queue-cv"]');assert(a.f.run.controls.stages.weighted.cv_requested);a.find('#wb-auto-cv-live').checked=false;await a.change('#wb-auto-cv-live','');assert.equal(a.f.run.controls.auto_cv,false);await a.click('[data-experiment="context"] [data-wb-action="move-up"]');assert.equal(a.f.run.controls.order[0],'context');pass('Skip, explicit CV, automatic-CV and reordering affect only the selected phase/run');
 let editor=a.find('[data-wb-editor="motion"]');editor.open=true;let note=a.find('[data-wb-note="motion"]');note.value='Anna: inspect support <script>pwned=true</script>';note.focus();a.d.listeners.input({target:note});await a.focus();assert.equal(a.find('[data-wb-note="motion"]').value,note.value);a.find('[data-wb-decision="motion"]').value='inconclusive';await a.click('[data-wb-editor="motion"] [data-wb-action="save-decision"]');assert.equal(a.f.run.controls.stages.motion.decision,'inconclusive');assert.match(a.f.run.controls.stages.motion.note,/<script>/);a.d.activeElement=null;await a.focus();assert.match(a.find('#wb-experiment-list').innerHTML,/&lt;script&gt;/);assert(!a.ctx.pwned);pass('Scientific notes survive refresh, persist with decisions, and remain inert text');
 await a.change('#wb-legacy-select',legacyId);await a.click('[data-wb-action="legacy-report"]');assert.match(a.find('#wb-report-frame').src,new RegExp(`/api/runs/${legacyId}/view/stages/`));await a.click('[data-wb-action="legacy-pause"]');assert.equal(a.legacy.status,'pausing');await a.change('#wb-dataset',dataId);await a.click('.wb-legacy-stage [data-wb-action="rerun"]');const rerun=a.requests.filter(x=>x.url==='/api/workbench/start').at(-1).body;assert.deepEqual(rerun.experiment_ids,['no-magnetometer']);assert.equal(rerun.dataset_id,dataId);assert(rerun.fresh_run);pass('Earlier evidence stays accessible; reruns use the selected new source without changing original records');
 a.f.preparation=null;await a.focus();await a.change('#wb-dataset',oldId);assert(a.find('#wb-start').disabled);assert(a.find('#wb-choose-context').disabled);await a.click('[data-wb-action="filter"][data-filter="reviewer"]');assert.equal(a.d.querySelectorAll('.wb-experiment').length,8);assert(!a.find('#wb-choose-window-2s').disabled);assert(!a.ctx.pwned);pass('Unsupported continuous hypotheses are disabled on older sources; reviewer checks remain selectable');
 await a.change('#wb-dataset',dataId);await a.click('[data-wb-action="filter"][data-filter="hypothesis"]');Object.assign(a.f.run.result.stages[0].cv,{status:'running',completed_folds:2,partial_report_html:'cv/local/partial/index.html',partial_result:{summary:{outer_folds:2},folds:[{},{}]}});await a.focus();await a.click('[data-experiment="local"] [data-wb-action="report"][data-phase="cv"]');assert.match(a.find('#wb-report-frame').src,/cv\/local\/partial\/index.html$/);assert.match(a.find('#wb-current-progress').innerHTML,/>2<\/strong>/);pass('Partial CV gets a distinct report and fold count independent of screening predictions');
 a.f.startError='<script>pwned=true</script> Source changed; import again.';await a.click('[data-experiment="raw-motion"] [data-wb-action="rerun"]');assert.match(a.find('#wb-error').textContent,/Source changed/);assert(!a.ctx.pwned);assert(a.find('#wb-notice').hidden);pass('Backend errors remain visible without claiming a successful new run');
 const b=await load({},'?studio_instance=wrong');assert(!b.state().ready);assert(b.find('#wb-start').disabled);assert.match(b.find('#wb-error').textContent,/another Studio instance/);assert.equal(b.requests.filter(x=>x.url==='/api/workbench').length,0);pass('Wrong launcher instance cannot initiate work or silently select another data workspace');
 const c=await load({run:{...fixtureRun(),status:'paused',compatibility:{compatible:false,reason:'Earlier numerical code.'}}});assert(c.find('#wb-resume').disabled);assert.match(c.find('#wb-current-progress').innerHTML,/Earlier numerical code/);assert(!c.find('#wb-rerun-all').disabled);pass('Incompatible older runs expose preserved evidence and a fresh rerun instead of broken resume');
 await c.click('#wb-rerun-all');
 assert.equal(c.find('#wb-notice').hidden,true);
 assert.match(c.find('#wb-preparation').textContent,/New analysis preparation running/);
 c.f.preparation={id:'prep',status:'failed',error:'Permission denied: part-9.progress.json'};
 await c.focus();
 assert.equal(c.find('#wb-notice').hidden,true);
 assert.match(c.find('.wb-launch #wb-preparation').textContent,/New analysis preparation failed.*part-9/);
 assert.equal(c.d.querySelector('#wb-current-panel #wb-preparation'),null);
 assert.match(c.find('#wb-current-progress').innerHTML,/Earlier numerical code/);
 assert.equal(c.find('#wb-rerun-all').disabled,false);
 await c.click('#wb-rerun-all');
 c.f.preparation={id:'prep',status:'completed',run_id:runId};
 await c.focus();
 assert.match(c.find('#wb-notice').textContent,/experiment plan is saved/i);
 assert.equal(c.find('#wb-preparation').hidden,true);
 pass('Queued and failed preparations stay with the new analysis; saved status follows a completed plan');
 const prepId='e'.repeat(32),when='2026-12-13T23:01:02Z';
 const original=fixtureRun(),older={...fixtureRun(),id:oldId,status:'failed',error:'Worker exited',logs:'Traceback\nLegacy failure'};
 const makeEvent=n=>({at:when,stage:'feature_extraction',level:'info',message:'Window '+n,rows:n,workers:8});
 const tail=Array.from({length:160},(_,i)=>makeEvent(i));
 const logs=await load({run:original,extraRun:older,preparation:{id:prepId,status:'running'},activity:{
   [prepId]:{events:[{at:when,stage:'raw_import',message:'Reading <img src=x onerror="pwned">',completed:2,total:15}]},
   [runId]:{events:tail,truncated:true}
 }});
 assert.match(logs.find('#wb-preparations-events').textContent,/Reading <img.*2 \/ 15/);
 assert.equal(logs.d.querySelector('#wb-preparations-events img'),null);
 assert.equal(logs.find('#wb-preparations-events time').getAttribute('datetime'),when);
 assert.equal(logs.find('#wb-preparations-history').href,'/api/workbench/activity/preparations/'+prepId+'/history.txt');
 assert.equal(logs.find('#wb-runs-history').href,'/api/workbench/activity/runs/'+runId+'/history.txt');
 const lines=logs.find('#wb-runs-events'),first=lines.firstElementChild,second=lines.children[1];
 assert.equal(lines.children.length,160);
 assert.match(first.textContent,/Window 0.*rows 0.*workers 8/);
 assert.match(logs.find('#wb-runs-note').textContent,/latest 160/);
 await logs.focus();
 assert.equal(lines.firstElementChild,first);
 lines.scrollTop=120;lines.listeners.scroll();
 assert.equal(logs.find('#wb-runs-follow').checked,false);
 logs.f.activity[runId].events=[...tail.slice(1),makeEvent(160)];
 await logs.focus();
 assert.equal(lines.firstElementChild,second);
 assert.equal(lines.scrollTop,100);
 logs.find('#wb-runs-follow').checked=true;logs.find('#wb-runs-follow').listeners.change();
 assert.equal(lines.scrollTop,lines.scrollHeight);
 let finishOldRequest;
 logs.f.activity[runId]=()=>new Promise(resolve=>{finishOldRequest=resolve;});
 await logs.focus();await logs.change('#wb-run-select',oldId);
 assert.equal(logs.find('#wb-worker-console').hidden,false);
 assert.equal(logs.find('#wb-worker-console').open,true);
 assert.match(logs.find('#wb-worker-output').textContent,/Legacy failure/);
 assert.match(lines.textContent,/Worker exited/);
 assert.equal(logs.find('#wb-runs-history').href,'/api/workbench/activity/runs/'+oldId+'/history.txt');
 finishOldRequest({id:runId,scope:'runs',events:[makeEvent(999)],worker_log:'stale traceback'});
 await settle();
 assert.doesNotMatch(lines.textContent,/Window/);
 assert.doesNotMatch(logs.find('#wb-worker-output').textContent,/stale/);
 assert.match(logs.find('#wb-preparations-events').textContent,/Reading/);
 const callsToOlder=()=>logs.requests.filter(r=>r.url.endsWith('/activity/runs/'+oldId)).length;
 const before=callsToOlder();await logs.poll();assert.equal(callsToOlder(),before);
 await logs.focus();assert.equal(callsToOlder(),before+1);
 pass('Preparation and run activity stay separate; bounded logs preserve reading position, stale responses cannot replace the selected run, and old worker tracebacks remain visible');
 let releaseActive;
 const finishing=await load({run:fixtureRun(),activity:{[runId]:()=>new Promise(resolve=>{releaseActive=resolve;})}});
 finishing.f.run.status='failed';
 finishing.f.run.logs='Fit process terminated';
 finishing.f.activity[runId]={events:[{at:when,level:'error',stage:'fit',message:'Stopped during fit'}]};
 await finishing.poll();
 assert.match(finishing.find('#wb-worker-output').textContent,/terminated/);
 releaseActive({id:runId,scope:'runs',events:[makeEvent(1)],worker_log:''});
 await settle();
 assert.match(finishing.find('#wb-runs-events').textContent,/Stopped during fit/);
 finishing.f.activity[runId]=()=>{throw Error('Unavailable');};await finishing.focus();
 assert.match(finishing.find('#wb-runs-note').textContent,/could not be refreshed/);
 assert.match(finishing.find('#wb-runs-events').textContent,/Stopped during fit/);
 assert(finishing.state().ready);
 pass('A terminal transition during a slow activity request fetches final diagnostics; activity errors leave the workbench and saved log usable');
 const temporal=fixtureRun();temporal.result.stages=[{id:'temporal-15s',label:'15-second recording blocks',classes:7,config:{validation:{strategy:'blocked_time',block_seconds:15,gap_seconds:3}},screening:{status:'completed',report_html:'screening/temporal-15s/index.html',result:{folds:[{test_animals:['DT1','DT2','DT5']}]}},cv:{status:'pending'}}];temporal.controls.order=['temporal-15s'];temporal.controls.stages={'temporal-15s':{screening:'run',cv:'run'}};const t=await load({run:temporal});await t.click('[data-wb-action="filter"][data-filter="reviewer"]');assert.match(t.find('#wb-experiment-list').innerHTML,/Evaluated animals \(within-animal split\)/);assert.match(t.find('#wb-design').innerHTML,/within-animal time-block/);assert(!t.find('#wb-design').innerHTML.includes('Quick animal holdout'));assert(!t.find('#wb-design').innerHTML.includes('All animals held out'));await t.click('[data-experiment="temporal-15s"] [data-wb-action="report"][data-phase="screening"]');assert.match(t.find('#wb-report-context').textContent,/within-animal time-block/);assert.match(t.find('#wb-report-title').textContent,/time-block screening/);pass('Temporal reviewer stages identify within-animal block screening and CV, without a false animal-holdout claim');
 const queue=await load();assert.equal(queue.find('#wb-legacy-select').value,legacyId);assert.match(queue.find('#wb-current-progress').innerHTML,/shares Studio/);assert.equal(queue.requests.filter(x=>x.method==='POST').length,0);await queue.click('[data-wb-action="legacy-blocker-pause"]');assert.equal(queue.legacy.status,'pausing');assert(queue.find('[data-wb-action="legacy-blocker-pause"]').disabled);const manual=await load({legacyKind:'validation'});assert.match(manual.find('#wb-current-progress').innerHTML,/advanced run controls/);assert.equal(manual.d.querySelector('[data-wb-action="legacy-blocker-pause"]'),null);assert.equal(manual.d.querySelector('[data-wb-action="legacy-pause"]'),null);pass('An active legacy worker is visible and selected, with an explicit safe pause only for resumable run kinds');
 const limits=await load();limits.find('#wb-threads').value='257';await limits.click('#wb-start');assert.match(limits.find('#wb-error').textContent,/256/);assert.equal(limits.requests.filter(x=>x.url==='/api/workbench/start').length,0);assert.equal(limits.find('#wb-threads').getAttribute('max'),'256');pass('The thread control matches the server range before a run request is sent');
 assert(a.requests.filter(x=>x.method==='POST').every(x=>x.headers['x-studio-token']==='session'));assert(!/https?:\/\//.test(fs.readFileSync(path.join(root,'validation_studio/static/workbench.css'),'utf8')));pass('All state-changing calls carry the session token and interface assets need no CDN');
 console.log(JSON.stringify({passed:checks.length,checks},null,2));
})().catch(e=>{console.error(e);process.exitCode=1;});
