/* Recommended local revision workflow. Scientific settings live on the server. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const list = value => Array.isArray(value) ? value : [];
  const active = run => !!run && ['queued','running','starting','pausing','cancelling'].includes(run.status);
  const complete = run => run?.status === 'completed';
  const overnight = run => run?.kind === 'overnight' || run?.result?.kind === 'overnight';
  const reportOnly = run => run?.operation === 'finish_without_10hz';
  const finishingReports = run => reportOnly(run) && active(run);
  const reportPhases = {verifying:'Checking saved evidence',reporting:'Checking stage reports',sensor_comparisons:'Comparing saved predictions',revision_packet:'Writing the revision package'};
  const identifier = value => typeof value === 'string' && /^[a-f0-9]{32}$/.test(value);
  const description = value => typeof value === 'string' ? value : value?.message || value?.detail || JSON.stringify(value);
  const stamp = value => {
    if (!value) return '';
    const date = new Date(value);
    return Number.isFinite(date.getTime()) ? date.toLocaleString(undefined, {month:'short',day:'numeric',hour:'2-digit',minute:'2-digit',second:'2-digit'}) : String(value);
  };
  const statuses = {pending:'Queued',waiting:'Waiting for overnight completion',ready:'Ready',running:'Running',queued:'Queued',completed:'Complete',withdrawn:'Withdrawn',failed:'Needs attention',needs_attention:'Needs attention',blocked:'Blocked',paused:'Paused',pausing:'Pausing',cancelled:'Stopped',interrupted:'Interrupted',partial:'Partial',not_run:'Not run',skipped:'Not run',budget_paused:'Budget reached',deferred:'Deferred'};
  const pill = status => `<span class="pill ${esc(status || 'neutral')}">${esc(statuses[status] || status || 'Ready')}</span>`;
  const PREVIEW = [
    {id:'primary',label:'Independent validation of the primary model',reason:'1-second output, all study animals held out in turn, with a matched Random Forest comparison.',required:true},
    {id:'no-magnetometer',label:'Remove the magnetometer',reason:'Keep acceleration and derived VeDBA to measure the contribution of the magnetometer.',required:true},
    {id:'temporal-15s',label:'15-second recording blocks',reason:'Check within-animal temporal separation with exclusion gaps.',required:true},
    {id:'temporal-60s',label:'60-second recording blocks',reason:'Repeat the temporal check with longer intervals.',required:true},
    {id:'window-2s',label:'2-second output intervals',reason:'Compare behavior prediction at a longer output interval.',required:false},
    {id:'window-3s',label:'3-second output intervals',reason:'Check the effect of increasing the output interval to three seconds.',required:false}
  ];
  const LAB_STAGES = [
    {id:'local',label:'Local reference on the revised data',features:49,classes:7,reason:'A fresh reference on the same continuous input.'},
    {id:'context',label:'Full recording context',features:104,classes:7,reason:'3-, 10- and 30-second context, including unlabelled neighbors.'},
    {id:'motion',label:'Movement and sensor-direction features',features:140,classes:7,reason:'Add bursts, change rates, stability and periodicity.'},
    {id:'weighted',label:'Mild class weights',features:140,classes:7,reason:'A capped weight estimated from training data only.'},
    {id:'rare-phase',label:'More training alignments for rare behaviors',features:140,classes:7,reason:'Running/Trotting at 0.25-second training offsets. Test output stays at 1 second.'},
    {id:'pooled',label:'Running + Trotting pooled',features:140,classes:6,reason:'A separate Fast locomotion class, compared in the same six-class space.'},
    {id:'raw-motion',label:'Raw movement peaks',features:140,classes:7,reason:'Compute only the 36 new motion features from unsmoothed acceleration; compare with the filtered motion test.'}
  ];
  const emptyOutputsHTML = $('outputs').innerHTML;
  const state = {token:'',service:null,overview:null,dataset:null,plan:null,run:null,child:null,activeRun:null,busy:'Connecting to Studio',error:'',notice:'',hours:12,poll:null,refreshing:false,suppressAutoRun:false,selectedRunId:null,
    lab:null,labSource:null,labPreparation:null,labDatasetId:null,labLoaded:false,labBusy:'',labError:''};

  async function api(path, {method='GET',body,form=false}={}) {
    const headers = {};
    if (method !== 'GET') headers['x-studio-token'] = state.token;
    if (body !== undefined && !form) headers['Content-Type'] = 'application/json';
    let response;
    try { response = await fetch(path,{method,headers,body:body === undefined ? undefined : form ? body : JSON.stringify(body),cache:'no-store'}); }
    catch (_) { throw new Error('The local service cannot be reached. Keep the launcher open and reconnect. Saved checkpoints remain on disk.'); }
    let data;
    try { data = await response.json(); }
    catch (_) { throw new Error(`The service returned an unreadable response (${response.status}). Open startup diagnostics and check the launcher.`); }
    if (!response.ok) {
      const detail = data.detail ?? data;
      const reasons = list(detail?.errors || detail?.plan?.errors).map(description);
      throw new Error(`${description(detail)}${reasons.length ? ' ' + reasons.join(' ') : ''}`);
    }
    return data;
  }

  function artifactUrl(path, view=false, run=state.run) {
    if (!identifier(run?.id) || typeof path !== 'string') return '';
    const clean = path.replace(/^artifacts\//,'');
    if (!clean || clean.startsWith('/') || clean.split('/').some(part=>!part || part==='.' || part==='..')) return '';
    return `/api/runs/${run.id}/${view?'view':'files'}/${clean.split('/').map(encodeURIComponent).join('/')}`;
  }
  function safeStageUrl(stage) {
    if (typeof stage.report_url === 'string' && stage.report_url.startsWith(`/api/runs/${state.run?.id}/view/`)) return stage.report_url;
    return artifactUrl(stage.report_html || stage.publication?.report_html && `${stage.artifacts_path || stage.relative_dir || 'stages/'+stage.id}/${stage.publication.report_html}`,true);
  }
  function allStages() { return list(state.run?.result?.stages || state.run?.stages || state.run?.plan?.stages || state.plan?.stages); }
  function allAnalysesSaved() { const requested=allStages().filter(stage=>stage.status!=='withdrawn'); return requested.length>0 && requested.every(stage=>stage.status==='completed'); }
  function currentActive() { return active(state.run) ? state.run : active(state.activeRun) ? state.activeRun : null; }
  function isBlocked() { const running=currentActive(); return !!running && running.id !== state.run?.id; }
  function datasetText() {
    if (state.dataset) {
      const rows = state.dataset.rows ?? state.dataset.inspection?.row_count ?? state.dataset.profile?.source?.rows;
      const count = Number.isFinite(Number(rows)) && rows != null ? `${Number(rows).toLocaleString()} source rows. ` : '';
      return `<span class="source-label">Selected study data</span><strong>${esc(state.dataset.filename || 'Saved study dataset')}</strong><p>${count}The revision preset uses the audited source and retains its provenance.</p>`;
    }
    if (state.run?.filename) return `<span class="source-label">Saved run’s study data</span><strong>${esc(state.run.filename)}</strong><p>Resume uses this run’s frozen data and settings.</p>`;
    if (state.overview?.study_available) return '<span class="source-label">Ready to import automatically</span><strong>Repository training data</strong><p>The combined study CSV will be imported and checked when you start. No file selection is needed.</p>';
    return '<span class="source-label">Study data needed</span><strong>Upload the training CSV or ZIP</strong><p>The repository archive is unavailable in this checkout. Choose the original study file to continue.</p>';
  }

  function renderControls() {
    const running = currentActive(), ownRunning = running && overnight(running) && running.id === state.run?.id;
    const finishing=ownRunning && finishingReports(state.run);
    const retirement=state.run?.ten_hz_retirement;
    const finishRetained=!!retirement?.available && !complete(state.run) && !ownRunning;
    $('connection').className = `pill ${state.service ? 'completed' : 'neutral'}`;
    $('connection').textContent = state.service ? 'Local service ready' : 'Connecting';
    $('source').innerHTML = state.overview ? datasetText() : '<span class="source-label">Study data</span><strong>Checking your existing workspace…</strong><p>No previous successful run is required.</p>';
    $('run-title').textContent = state.busy ? 'Preparing your workspace' : finishing ? (state.run.status==='queued'?'Report completion is queued':'Finishing the revision package') : ownRunning ? 'The queue is working' : complete(state.run) ? 'The revision package is ready' : state.run ? 'Continue from saved work' : 'Ready when you are';
    const primary = $('primary');
    let label,disabled=false,help;
    if (state.busy) { label=state.busy+'…';disabled=true;help='Completed work remains saved. The page will update automatically.'; }
    else if (!state.service || !state.overview) { label='Reconnect to Studio';primary.dataset.action='reconnect';help='Open the launcher and reconnect to this local workspace.'; }
    else if (running && overnight(running)) {
      label=ownRunning ? running.status==='pausing'?(finishing?'Pausing after the current step':'Pausing after the current fold'):running.status==='queued'?'Queued after the current analysis':finishing?'Finishing saved reports':'Overnight revision is running' : 'An overnight revision is already active';
      disabled=true;
      help=finishing?(running.status==='queued'?'Report completion will start when the worker is free. Saved analyses remain available. Keep the launcher running.':'Saved evidence is being checked, predictions compared, and the revision package prepared. Keep the launcher running; you can close this browser tab.'):ownRunning?'You can close this browser tab. Keep the launcher running and prevent the computer from sleeping.':'Open the active overnight run from the history below to monitor its progress.';
    }
    else if (complete(state.run)) { label='All planned work is complete';disabled=true;help='Open the revision brief below. Prepare a new run only if the source data or analysis plan changes.'; }
    else if (!state.run && (state.plan?.ok === false || state.plan?.can_run === false)) { label='Resolve the data checks below';disabled=true;help='The preflight describes the exact issue. No models have been fitted.'; }
    else if (finishRetained) { label='Finish without 0.1-second test';disabled=!retirement.eligible;help=retirement.eligible?'Verify the eight saved analyses and finish their reports. Completed models are reused, and the withdrawn test remains documented.':retirement.reason; }
    else if (running) { label=state.run?'Queue resumed work after current run':'Queue overnight after current run';help='Your existing analysis continues. The overnight queue starts automatically when it finishes.'; }
    else if (state.run && overnight(state.run)) { label='Resume overnight revision';help='Verified completed folds are reused. The new time budget starts when you resume.'; }
    else if (!state.dataset && !state.overview.study_available) { label='Choose the study CSV or ZIP';primary.dataset.action='upload';help='A CSV or ZIP import is enough. The preset handles the scientific settings.'; }
    else { label='Start overnight revision';help='One click imports any needed study data, checks the fixed plan, and starts the priority queue.'; }
    if (state.service && state.overview && (state.dataset || state.overview.study_available || state.run)) primary.dataset.action='start';
    if (state.service && state.overview && finishRetained) primary.dataset.action='finish-without-10hz';
    primary.disabled=disabled;
    primary.innerHTML=(state.busy?'<span class="spinner" aria-hidden="true"></span>':'')+esc(label);
    $('action-help').textContent=help;
    $('active-notice').hidden=!running || ownRunning;
    if (running && !ownRunning) $('active-notice').innerHTML=`<strong>Your existing run is still active.</strong><br>${esc(running.filename || 'Existing analysis')} · ${esc(running.progress?.message || statuses[running.status] || running.status)}<br>${running.kind==='revision_lab'?'<a href="#revision-lab-panel">View the next experiments below</a>':'<a href="/index.html#run">Open the advanced workspace</a>'}`;
    $('stop').hidden=!ownRunning;
    $('stop').disabled=!!state.busy || state.run?.status==='pausing';
    $('stop').textContent=state.run?.status==='pausing'?(finishing?'Pause requested; finishing this step':'Pause requested; finishing this fold'):(finishing?'Pause after the current step':'Pause after the current fold');
    $('hours').disabled=!!state.busy || !!running && overnight(running);
    $('choose-file').disabled=!!state.busy || !!running && overnight(running);
    $('new-run').hidden=!state.run || !!running && overnight(running);
    $('new-run').disabled=!!state.busy;
    $('threads').textContent=state.overview?.threads?`Compute: ${state.overview.threads} CPU threads per fit, selected automatically. Models and stages run in sequence to keep resource use bounded.`:'';
    $('progress-region').hidden=!state.run;
    if (state.run) {
      const progress=state.run.progress || {}, stages=allStages(), finished=stages.filter(s=>s.status==='completed').length;
      const withdrawn=stages.filter(s=>s.status==='withdrawn').length,requested=stages.length-withdrawn;
      const total=Number(progress.total),done=Number(progress.completed);
      const fraction=total>0 && Number.isFinite(done) ? Math.max(0,Math.min(1,done/total)) : stages.length ? finished/stages.length : 0;
      $('progress').value=complete(state.run)?1:fraction;
      $('progress').ariaLabel=finishing?'Current report-completion step progress':'Overnight queue progress';
      $('progress-title').textContent=finishing?(state.run.status==='pausing'?'Pausing report completion':state.run.status==='queued'?'Report completion queued':reportPhases[progress.stage] || 'Completing saved reports'):(statuses[state.run.status] || state.run.status || 'Saved run');
      $('progress-count').textContent=stages.length?`${finished} / ${requested} ${finishing?'analyses':'stages'} complete${withdrawn?' · '+withdrawn+' withdrawn':''}${finishing?' · package pending':''}`:'';
      $('progress-message').textContent=progress.message || state.run.error || 'Loading saved progress.';
      $('elapsed').textContent=`Started ${stamp(state.run.created_at)}${state.run.updated_at?' · Updated '+stamp(state.run.updated_at):''}`;
    }
  }

  function renderStages() {
    const stages=allStages(), shown=stages.length?stages:PREVIEW;
    const withdrawn=stages.filter(s=>s.status==='withdrawn').length;
    $('queue-count').textContent=stages.length?`${stages.length-withdrawn} requested stages${withdrawn?' · '+withdrawn+' withdrawn':''}`:'Fixed revision plan';
    $('stages').innerHTML=shown.map((stage,index)=>{
      const status=!state.run && stage.status==='pending'?'ready':stage.status || (state.run?'pending':'ready');
      const report=stage.status==='completed'?safeStageUrl(stage):'';
      const dataPath=stage.metrics_csv || stage.table_csv;
      const data=stage.status==='completed'&&dataPath?artifactUrl(dataPath):'';
      const priority=stage.required===false?'Additional check':'Core evidence';
      const error=status==='withdrawn'?'':(stage.error?`<p class="stage-error">${esc(description(stage.error))}</p>`:'')+(stage.publication_error?`<p class="stage-error">Analysis saved; figures need attention: ${esc(description(stage.publication_error))}</p>`:'');
      const links=report||data?`<div class="stage-links">${report?`<a href="${esc(report)}" target="_blank" rel="noopener">Open completed report ↗</a>`:''}${data?`<a href="${esc(data)}" download>Exact results ↓</a>`:''}</div>`:'';
      const reason=status==='withdrawn'?(stage.withdrawal_reason || 'Removed from the requested analyses. Previous files and the original plan remain saved.'):(stage.reason || stage.description || priority);
      return `<li class="stage" data-stage-id="${esc(stage.id)}" data-status="${esc(status)}"><div class="stage-number" aria-hidden="true">${status==='completed'?'✓':status==='withdrawn'?'–':index+1}</div><div><h3>${esc(stage.label || stage.title || stage.id)}</h3><p>${esc(reason)}</p>${error}${links}</div>${pill(status)}</li>`;
    }).join('');
    const errors=list(state.plan?.errors).map(description);
    $('plan-warning').hidden=!errors.length;
    if (errors.length) $('plan-warning').innerHTML=`<strong>Preflight needs attention</strong><ul>${errors.map(e=>'<li>'+esc(e)+'</li>').join('')}</ul>`;
  }

  function packetLinks() {
    const packet=state.run?.result?.revision_packet || state.run?.revision_packet || {};
    const links=[],seen=new Set();
    const add=(label,path,detail='')=>{
      if (typeof path!=='string' || seen.has(path) || !/\.(html|md|txt|csv|json|pdf|docx|zip)$/i.test(path)) return;
      const view=/\.(html|pdf)$/i.test(path),url=artifactUrl(path,view);
      if (!url) return;
      seen.add(path);links.push({label,url,view,detail});
    };
    for (const [key,label] of [['report_html','Open the revision brief'],['html','Open the revision brief'],['read_me','Start here'],['manuscript_md','Manuscript changes'],['manuscript','Manuscript changes'],['reviewer_index','Reviewer evidence index'],['reviewer_index_csv','Reviewer evidence index'],['author_actions','Author facts still needed'],['summary_csv','Exact summary table']]) add(label,packet[key]);
    for (const file of list(packet.files || packet.artifacts)) {
      if (typeof file==='string') add(file.split('/').pop().replaceAll('_',' '),file);
      else add(file.label || file.title || file.filename || 'Revision output',file.path || file.filename,file.description || '');
    }
    for (const [key,value] of Object.entries(packet)) if (typeof value==='string' && !seen.has(value)) add(key.replaceAll('_',' ').replace(/^./,c=>c.toUpperCase()),value);
    return links;
  }

  function renderOutputs() {
    if (!state.run) {
      $('outputs').innerHTML=emptyOutputsHTML;
      $('outputs-status').className='pill neutral';
      $('outputs-status').textContent='Prepared incrementally';
      return;
    }
    const stages=allStages(),finished=stages.filter(s=>s.status==='completed'),links=packetLinks();
    const some=finished.length>0 || links.length>0;
    const finishing=finishingReports(state.run), saved=allAnalysesSaved();
    $('outputs-status').className=`pill ${complete(state.run)?'completed':some?'partial':'neutral'}`;
    $('outputs-status').textContent=complete(state.run)?'Package ready':finishing?'Completing revision package':some?'Partial evidence available':'Preparing evidence';
    const message=complete(state.run)?(state.run.result?.scope_amendment?'The eight retained analyses and reports are complete. The 0.1-second test was withdrawn, and its original record is preserved. Check the revision brief and author actions before editing the paper.':'The fixed queue has finished. Check the revision brief and author actions before editing the paper.'):finishing&&saved?'All requested analyses are saved. The remaining work checks their reports, calculates comparisons from saved predictions, and finishes the revision package. Individual reports are available below; the consolidated package is still being updated.':some?'Completed analyses are available now. Unfinished stages remain explicit; this is a partial revision package.':'Each completed stage will make its results available here. No incomplete fold is presented as a finished estimate.';
    let html='<p class="muted">'+esc(message)+'</p>';
    if (links.length) html+='<div class="output-grid">'+links.map(link=>`<a class="output-link" href="${esc(link.url)}"${link.view?' target="_blank" rel="noopener"':' download'}><span><strong>${esc(link.label)}</strong>${link.detail?'<small>'+esc(link.detail)+'</small>':''}</span><span class="arrow" aria-hidden="true">${link.view?'↗':'↓'}</span></a>`).join('')+'</div>';
    else if (finished.length) html+='<p class="small muted">Use the report links beside each completed stage above. The consolidated brief is being prepared.</p>';
    if (!active(state.run) && identifier(state.run.id)) html+=`<a class="button secondary" href="/api/runs/${state.run.id}/download">Download ${complete(state.run)?'the revision package':'saved evidence and status'} (.zip) ↓</a>`;
    if (active(state.run)) html+='<p class="small muted">Individual completed files can be opened while the queue runs. The full ZIP is available when the worker pauses or finishes.</p>';
    $('outputs').innerHTML=html;
  }

  function renderAssumptions() {
    const source=state.plan || state.run?.result?.plan || state.run?.plan || {};
    const assumptions=list(source.assumptions || state.run?.result?.assumptions);
    const defaults=[
      'The primary analysis uses the existing feature family and 1-second behavioral output. Validation holds out whole biological animals; tuning uses only outer training data.',
      'Smoothing and derived features are computed within the assigned partitions. The data audit records reconstructed timing and retained repeated records.',
      'A 1-second output epoch is distinct from a logger acquiring signals at 1 Hz. Reconstructed timestamps do not establish a measured acquisition-rate comparison.',
      'All prespecified results are retained, including weak results and unsupported classes. The preset does not pick a primary result by its score.',
      'Details such as video selection, annotator reliability, and collar deployment must come from the authors. The revision package marks unresolved author facts.'
    ];
    $('assumption-content').innerHTML='<ul>'+(assumptions.length?assumptions:defaults).map(item=>'<li>'+esc(description(item))+'</li>').join('')+'</ul>';
    const workload=source.workload;
    if (workload && typeof workload==='object') {
      const fits=workload.model_fits ?? workload.total_fits ?? workload.fits,folds=workload.outer_folds;
      if (fits!=null || folds!=null) $('assumption-content').innerHTML+=`<p class="small muted">${fits!=null?esc(fits)+' planned model fits. ':''}${folds!=null?esc(folds)+' outer folds. ':''}Timing depends on data size and hardware; the time budget is not a completion guarantee.</p>`;
    }
  }

  function renderHistory() {
    const runs=list(state.overview?.runs).filter(run=>!['multitemporal','revision_lab'].includes(run.kind));
    $('history-count').textContent=runs.length?`(${runs.length})`:'';
    $('history-content').innerHTML=runs.length?runs.slice(0,12).map(run=>`<div class="history-row"><div><strong>${overnight(run)?'Overnight revision':'Advanced analysis'}</strong><p class="filename">${esc(run.filename || 'Saved study data')}</p><p>${esc(stamp(run.created_at))}${run.demo?' · Synthetic demonstration':''}</p></div><div class="history-meta">${pill(run.status)}${overnight(run)&&identifier(run.id)?`<button class="button secondary" data-action="view-run" data-run="${run.id}"${state.busy?' disabled':''}>${state.run?.id===run.id?'Selected':'View'}</button>`:'<a href="/index.html#run">Advanced ↗</a>'}</div></div>`).join(''):'<p class="muted">No saved runs yet. Your first overnight run will appear here.</p>';
  }
  function renderTemporal() {
    const child=state.child?.parent_run_id===state.run?.id ? state.child : null;
    const available=!!state.service&&!!state.overview&&overnight(state.run)&&identifier(state.run?.id);
    const newCompatible=!!child?.compatibility?.can_create_new;
    const parentFinishing=finishingReports(state.run);
    $('temporal-add').disabled=!!state.busy || !available || !!child&&!newCompatible;
    $('temporal-add').textContent=newCompatible?'Prepare new compatible test':child?'Additional test saved':complete(state.run)?'Start additional temporal-context test':'Add after the overnight run';
    $('temporal-help').textContent=!available?'Start or select an overnight run first. This separate comparison waits until every overnight stage has finished.':
      newCompatible?'The saved additional test belongs to earlier software. Prepare a new fixed comparison; its existing results and the overnight revision are preserved.':
      child&&parentFinishing?'The additional test is saved. It waits for the comparisons and final revision package to finish. Keep the launcher open.':
      child?'The additional test is saved with this overnight run. You can close the browser tab; keep the launcher open.':
      complete(state.run)?'One click schedules the fixed comparison when the worker is free. Both models are fitted afresh.':
      'You can add this now. It waits until all requested overnight analyses and reports are complete. A documented withdrawal of the old 0.1-second test is respected.';
    $('temporal-progress').hidden=!child;
    $('temporal-progress').innerHTML=child?pill(child.status)+`<p>${esc(child.error || (child.status==='waiting'&&parentFinishing?'Waiting for the saved comparisons and final revision package.':child.progress?.message) || '')}</p>`:'';
    const ongoing=active(child)||child?.status==='waiting';
    $('temporal-pause').hidden=!ongoing||child?.status==='cancelling';
    $('temporal-pause').disabled=!!state.busy || child?.status==='pausing';
    $('temporal-resume').hidden=!child||!['paused','failed','needs_attention','interrupted','cancelled','blocked'].includes(child.status);
    $('temporal-resume').disabled=!!state.busy||child?.compatibility?.compatible===false;
    $('temporal-cancel').hidden=!child||!['waiting','queued','running','pausing','paused','blocked'].includes(child.status);
    $('temporal-cancel').disabled=!!state.busy;
    const packet=child?.result?.temporal_packet || {};
    const report=artifactUrl(packet.report_html,true,child);
    let output=report?`<p><a href="${esc(report)}" target="_blank" rel="noopener">Open temporal-context comparison ↗</a></p>`:'';
    const coverage=artifactUrl(packet.coverage_csv,false,child);
    if(coverage)output+=`<p><a href="${esc(coverage)}" download>Context coverage by animal and behavior ↓</a></p>`;
    if(child&&!active(child)&&child.status!=='waiting'&&identifier(child.id))output+=`<p><a href="/api/runs/${child.id}/download">Download ${complete(child)?'additional results':'saved additional evidence'} (.zip) ↓</a></p>`;
    $('temporal-outputs').innerHTML=output;
  }
  function renderLab() {
    const run=state.lab,prep=state.labPreparation,source=state.labSource;
    const preparing=!!prep&&['queued','running'].includes(prep.status);
    const selected=state.labDatasetId || (source?.source_kind==='uploaded_revision'?source.dataset_id:null);
    const differentSource=identifier(selected)&&!!run&&run.dataset_id!==selected;
    const ongoing=active(run)||run?.status==='waiting';
    const newCompatible=!!run?.compatibility?.can_create_new&&!ongoing;
    const start=$('lab-start');
    const ready=!!state.service&&state.labLoaded;
    $('lab-error').hidden=!state.labError;
    $('lab-error').textContent=state.labError;
    $('lab-status').className=`pill ${preparing?'preparing':run?.status||'neutral'}`;
    $('lab-status').textContent=preparing?'Preparing data':run?(statuses[run.status]||run.status):'7 fixed tests';
    const fileCount=Number(source?.file_count),bytes=Number(source?.total_bytes);
    const sourceDetail=[fileCount>0?`${fileCount.toLocaleString()} source files`:null,bytes>0?`${(bytes/1024/1024).toFixed(0)} MB`:null].filter(Boolean).join(' · ');
    $('lab-source').innerHTML=!state.labLoaded?'<strong>Checking the revised data…</strong><span>The TXT recordings and their explanation workbook are imported together.</span>':
      source?.available||identifier(selected)?`<strong>${source?.source_kind==='uploaded_revision'?'Uploaded continuous recordings':'Revised continuous recordings'}</strong><span>${esc(sourceDetail || source?.message || 'The revised dataset is available.')} Millisecond timestamps; OTHER / 0 is context only.</span>`:
      '<strong>Revised recordings needed</strong><span>Select all TXT parts and the explanation XLSX together, or one ZIP containing both. Every part stays attached to its animal.</span>';
    let label='Start the seven fixed tests',help='One click imports and checks the revised data, then queues all seven tests. Keep the launcher open and prevent sleep.',disabled=false;
    if(state.labBusy){label=state.labBusy+'…';help='The request is being saved. Completed work remains available.';disabled=true;}
    else if(!ready){label='Checking the next tests…';disabled=true;help='Reconnect to Studio if the local service is unavailable.';}
    else if(preparing){label='Preparing the revised recordings…';disabled=true;help='Import and audit continue in the local service. You can close this tab; keep the launcher open.';}
    else if(ongoing){label=run.status==='queued'||run.status==='waiting'?'Next tests are queued':run.status==='pausing'?'Pausing after the current fold':'Next experiments are running';disabled=true;help=run.status==='queued'||run.status==='waiting'?'The saved sequence starts when the current worker is free. Keep the launcher running.':'Completed folds are saved. You can close this browser tab; keep the launcher running.';}
    else if(newCompatible&&!differentSource){label='Prepare new compatible tests';help=run.compatibility.reason||'The saved tests use earlier analysis code. Prepare a new fixed sequence; previous results remain saved.';}
    else if(run&&!differentSource){label=complete(run)?'All seven tests are complete':'The test sequence is saved';disabled=true;help=complete(run)?'Open the comparison and stage reports below. Check both improvements and deteriorations.':'Resume the saved sequence below. Completed folds are reused.';}
    else if(!source?.available&&!identifier(selected)){label='Choose the revised recordings';help='Upload the TXT files and explanation workbook together, or one ZIP. Scientific settings are fixed.';}
    else if(prep?.status==='completed'&&!run){help='The revised data are checked. Start the fixed sequence when you are ready.';}
    start.disabled=disabled;
    start.dataset.action=!source?.available&&!identifier(selected)&&ready&&!preparing&&!run?'lab-upload':'lab-start';
    start.innerHTML=(state.labBusy||preparing?'<span class="spinner" aria-hidden="true"></span>':'')+esc(label);
    $('lab-help').textContent=help;
    const progress=preparing?prep.progress||{}:run?.progress||{};
    $('lab-progress-region').hidden=!preparing&&!run&&!prep;
    const stages=list(run?.result?.stages || run?.stages || run?.plan?.stages);
    const finished=stages.filter(stage=>stage.status==='completed').length;
    $('lab-progress-title').textContent=preparing?'Importing and checking data':run?(statuses[run.status]||run.status):prep?(statuses[prep.status]||prep.status):'';
    $('lab-progress-count').textContent=preparing&&Number(progress.total)>0?`${Number(progress.completed||0).toLocaleString()} / ${Number(progress.total).toLocaleString()}`:run?`${finished} / ${LAB_STAGES.length} stages complete`:'';
    const total=Number(progress.total),done=Number(progress.completed||0);
    const fraction=total>0&&Number.isFinite(total)&&Number.isFinite(done)?done/total:run?finished/LAB_STAGES.length:0;
    $('lab-progress').value=complete(run)&&!preparing?1:Math.max(0,Math.min(1,fraction));
    $('lab-progress').ariaLabel=preparing?'Revised recording import progress':'Current next-experiment step progress';
    $('lab-progress-message').textContent=(preparing?prep.error:run?.error)||progress.message||prep?.error||'Preparing the fixed comparison.';
    $('lab-elapsed').textContent=run?`Started ${stamp(run.created_at)}${run.updated_at?' · Updated '+stamp(run.updated_at):''}`:Number(progress.rows)>0?`${Number(progress.rows).toLocaleString()} source rows processed`:'';
    $('lab-pause').hidden=!ongoing||run?.status==='cancelling';
    $('lab-pause').disabled=!!state.labBusy||run?.status==='pausing';
    $('lab-pause').textContent=run?.status==='pausing'?'Pause requested; finishing this fold':'Pause after this fold';
    $('lab-resume').hidden=!run||!['paused','budget_paused','failed','needs_attention','interrupted','cancelled','blocked'].includes(run.status);
    $('lab-resume').disabled=!!state.labBusy||preparing||differentSource||run?.compatibility?.compatible===false;
    $('lab-cancel').hidden=!run||!['waiting','queued','running','pausing','paused','budget_paused','blocked'].includes(run.status);
    $('lab-cancel').disabled=!!state.labBusy;
    $('lab-upload').disabled=!!state.labBusy||preparing||ongoing||!ready;
    $('lab-stage-count').textContent=run?`${finished} / ${LAB_STAGES.length} complete`:'';
    const shown=stages.length?stages:LAB_STAGES;
    $('lab-stages').innerHTML=shown.map(stage=>{
      const reference=LAB_STAGES.find(item=>item.id===stage.id)||{};
      const status=stage.status||(run?'pending':'ready');
      const report=stage.status==='completed'?artifactUrl(stage.report_html || (stage.publication?.report_html?`${stage.artifacts_path || 'stages/'+stage.id}/${stage.publication.report_html}`:''),true,run):'';
      return `<li class="lab-stage" data-status="${esc(status)}"><div><h4>${esc(reference.label || stage.label || stage.id)}</h4><p>${esc(stage.features ?? reference.features)} features · ${esc(stage.classes ?? reference.classes)} classes</p><p>${esc(reference.reason||'')}</p>${pill(status)}${report?`<p><a href="${esc(report)}" target="_blank" rel="noopener">Figures, importance and report ↗</a></p>`:''}${stage.error||stage.publication_error?`<p class="stage-error">${esc(description(stage.error||stage.publication_error))}</p>`:''}</div></li>`;
    }).join('');
    const packet=run?.result?.next_tests_packet || run?.result?.revision_lab_packet || run?.result?.packet || {};
    const report=artifactUrl(packet.report_html,true,run);
    let output=report?`<p><a href="${esc(report)}" target="_blank" rel="noopener"><strong>Open the seven-test comparison ↗</strong></a></p>`:'';
    for(const [key,title] of [['per_class_csv','Per-class results'],['per_animal_csv','Results for each animal'],['comparisons_json','Matched comparisons'],['manuscript_md','Manuscript draft']]){
      const url=artifactUrl(packet[key],false,run);if(url)output+=`<p><a href="${esc(url)}" download>${esc(title)} ↓</a></p>`;
    }
    if(run&&!ongoing&&identifier(run.id))output+=`<a class="button secondary" href="/api/runs/${run.id}/download">Download ${complete(run)?'next-test results':'saved next-test evidence'} (.zip) ↓</a>`;
    $('lab-outputs').innerHTML=output;
  }
  function render() {
    $('error').hidden=!state.error;
    $('error').innerHTML=state.error?`${esc(state.error)}${!state.service||!state.overview?'<br><button class="button secondary small-button" data-action="reconnect">Reconnect to Studio</button>':''}`:'';
    $('notice').hidden=!state.notice;
    $('notice').textContent=state.notice;
    renderControls();renderStages();renderOutputs();renderAssumptions();renderHistory();renderTemporal();renderLab();
  }

  function applyOverview(value,{initial=false}={}) {
    state.overview=value;
    state.activeRun=value.active_run || list(value.runs).find(active) || null;
    if (initial) {
      const hours=Number(value.default_hours);state.hours=Number.isFinite(hours)?hours:12;$('hours').value=state.hours;
      const requested=new URLSearchParams(location.search).get('run');
      const saved=list(value.runs).find(r=>identifier(requested)&&r.id===requested&&overnight(r)) || list(value.runs).find(r=>overnight(r)&&active(r)) || list(value.runs).find(overnight);
      if (saved) {state.run=saved;state.selectedRunId=saved.id;}
    }
    if (!state.dataset) {
      const candidates=list(value.datasets).filter(d=>!d.demo && !d.synthetic && d.profile?.profile_id!=='red-deer-continuous-revision-v1').sort((a,b)=>String(b.created_at||'').localeCompare(String(a.created_at||'')));
      state.dataset=state.run ? candidates.find(d=>d.id===state.run.dataset_id) || null : candidates[0] || null;
    }
  }

  async function loadPlan() {
    if (!identifier(state.dataset?.id) || state.run) return;
    state.busy='Checking the fixed revision plan';render();
    state.plan=await api(`/api/datasets/${state.dataset.id}/overnight-plan`,{method:'POST',body:{}});
  }

  async function refresh({initial=false}={}) {
    if (state.refreshing) return;
    state.refreshing=true;
    try {
      applyOverview(await api('/api/overnight'),{initial});
      if (identifier(state.run?.id)) {
        const value=await api(`/api/runs/${state.run.id}`);
        if (overnight(value)) state.run=value;
        state.child=(await api(`/api/runs/${state.run.id}/multitemporal`)).run || null;
      }
      await refreshLab();
      if (initial) await loadPlan();
    } finally {state.refreshing=false;}
  }

  async function refreshLab() {
    try {
      const value=await api('/api/revision-lab');
      state.lab=value.run||null;state.labSource=value.source||{};state.labPreparation=value.preparation||null;state.labLoaded=true;
      if(value.preparation?.source_kind==='uploaded_revision'&&identifier(value.preparation.dataset_id)&&value.preparation.status==='completed')state.labDatasetId=value.preparation.dataset_id;
      else if(value.source?.source_kind==='uploaded_revision'&&identifier(value.source.dataset_id))state.labDatasetId=value.source.dataset_id;
      else state.labDatasetId=null;
      if(state.labError.startsWith('Cannot check the next experiments:'))state.labError='';
      if(['failed','interrupted'].includes(value.preparation?.status))state.labError=value.preparation.error||'The revised-data preparation stopped. Check the source files, then retry.';
    }catch(error){state.labError='Cannot check the next experiments: '+error.message;}
  }

  async function connect() {
    if (state.busy && state.busy!=='Connecting to Studio') return;
    clearTimeout(state.poll);state.error='';state.busy='Connecting to Studio';render();
    try {
      const bootstrap=await api('/api/bootstrap');
      state.token=bootstrap.session_token;
      state.service=bootstrap.service || {};
      const expected=new URLSearchParams(location.search).get('studio_instance');
      if (expected && state.service.instance_id && expected!==state.service.instance_id) {
        state.service=null;
        throw new Error('This page belongs to another Studio instance. Open the ready URL printed by the current launcher so the data and runs come from the intended workspace.');
      }
      $('version').textContent=`Deer Validation Studio${state.service.version?' '+state.service.version:''}${state.service.build_id?' · build '+state.service.build_id:''} · local workspace`;
      await refresh({initial:true});
    } catch(error) {state.error=error.message;}
    finally {state.busy=null;render();schedulePoll();}
  }

  function schedulePoll() {
    clearTimeout(state.poll);
    state.poll=setTimeout(async()=>{
      if (!state.busy && state.service && state.overview) {
        try { await refresh(); if (state.error.startsWith('The local service cannot be reached')) state.error=''; }
        catch(error) {state.error=error.message;}
        render();
      }
      schedulePoll();
    },4000);
  }

  async function start() {
    if (state.busy || currentActive() && overnight(currentActive()) || complete(state.run)) return;
    const hours=Number($('hours').value);
    if (!Number.isFinite(hours)||hours<0.25||hours>168) {state.error='Choose a time budget between 0.25 and 168 hours.';render();$('hours').focus();return;}
    state.hours=hours;state.error='';state.notice='';state.busy=state.run?'Resuming verified work':'Preparing the overnight run';render();
    try {
      if (state.run && overnight(state.run)) {
        state.run=await api(`/api/runs/${state.run.id}/resume`,{method:'POST',body:{hours}});
      } else {
        if (!state.dataset) {
          state.busy='Importing the repository study data';render();
          state.dataset=await api('/api/study-data/import',{method:'POST',body:{}});
        }
        if (state.dataset.demo || state.dataset.synthetic) throw new Error('The overnight revision requires the actual study data. Synthetic demonstrations cannot supply manuscript evidence.');
        // Recheck at launch rather than trusting a preview from a previous page visit.
        state.busy='Checking the fixed revision plan';render();
        state.plan=await api(`/api/datasets/${state.dataset.id}/overnight-plan`,{method:'POST',body:{}});
        if (state.plan.ok===false || state.plan.can_run===false) {state.notice='The preflight needs attention before models can run. The exact checks are listed beside the queue.';return;}
        state.busy='Starting the priority queue';render();
        state.run=await api('/api/overnight/start',{method:'POST',body:{dataset_id:state.dataset.id,hours}});
        if (overnight(state.run) && !active(state.run) && !complete(state.run)) {
          state.busy='Resuming the matching saved revision';render();
          state.run=await api(`/api/runs/${state.run.id}/resume`,{method:'POST',body:{hours}});
        }
      }
      state.selectedRunId=state.run.id;
      history.replaceState(null,'',`/overnight.html?run=${encodeURIComponent(state.run.id)}`);
      state.notice=complete(state.run)?'This exact revision plan has already completed. Its saved package is available below.':state.run.status==='queued'?'The overnight revision is queued and will start automatically when the worker is available. Keep the launcher open and prevent sleep.':'The queue is running on this computer. Keep the launcher open and prevent sleep. You can close this browser tab and return later.';
      await refresh();
    } catch(error) {state.error=error.message;}
    finally {state.busy=null;render();}
  }

  async function finishWithout10Hz() {
    if (state.busy || !overnight(state.run) || !state.run?.ten_hz_retirement?.eligible || active(state.run)) return;
    state.busy='Finishing the retained revision';state.error='';state.notice='';render();
    try {
      state.run=await api(`/api/runs/${state.run.id}/finish-without-10hz`,{method:'POST',body:{}});
      state.notice='The saved analyses will be verified and their reports completed. The 0.1-second test is withdrawn; no completed model is refitted.';
      await refresh();
    } catch(error) {state.error=error.message;}
    finally {state.busy=null;render();}
  }

  async function pause() {
    if (state.busy || !active(state.run) || !overnight(state.run) || state.run.status==='pausing') return;
    state.busy='Requesting a pause';state.error='';render();
    try {
      state.run=await api(`/api/runs/${state.run.id}/pause`,{method:'POST',body:{}});
      state.notice=reportOnly(state.run)?'Pause requested. Report completion stops at its next safe checkpoint. Saved analyses and completed comparisons remain available.':'Pause requested. The current fold can finish and save its checkpoint before the queue stops.';
    } catch(error) {state.error=error.message;}
    finally {state.busy=null;render();}
  }

  async function upload(file) {
    if (!file || state.busy || currentActive() && overnight(currentActive())) return;
    state.busy='Importing and auditing the study data';state.error='';state.notice='';render();
    try {
      const body=new FormData();body.append('file',file);
      state.dataset=await api('/api/datasets',{method:'POST',body,form:true});
      state.run=null;state.child=null;state.selectedRunId=null;state.plan=null;state.suppressAutoRun=true;
      history.replaceState(null,'','/overnight.html');
      await loadPlan();
      state.notice='The uploaded study data are selected. The fixed revision plan is ready to inspect below.';
    } catch(error) {state.error=error.message;}
    finally {state.busy=null;$('dataset-file').value='';render();}
  }

  async function viewRun(id) {
    if (state.busy || !identifier(id)) return;
    state.busy='Opening saved progress';state.error='';state.notice='';render();
    try {
      const value=await api(`/api/runs/${id}`);
      if (!overnight(value)) throw new Error('Open this older analysis in the advanced workspace.');
      state.run=value;state.selectedRunId=id;state.plan=null;
      state.child=(await api(`/api/runs/${id}/multitemporal`)).run || null;
      state.dataset=list(state.overview?.datasets).find(d=>d.id===value.dataset_id)||null;
      history.replaceState(null,'',`/overnight.html?run=${encodeURIComponent(id)}`);
    } catch(error) {state.error=error.message;}
    finally {state.busy=null;render();}
  }

  async function newRun() {
    if (state.busy || currentActive() && overnight(currentActive())) return;
    state.run=null;state.child=null;state.selectedRunId=null;state.plan=null;state.suppressAutoRun=true;state.error='';state.notice='A new run will preserve every previous result. The same fixed analysis plan will be checked again.';
    history.replaceState(null,'','/overnight.html');
    try {await loadPlan();}catch(error){state.error=error.message;}finally{state.busy=null;render();}
  }

  async function temporalAction(action) {
    if(state.busy||!overnight(state.run)||!identifier(state.run?.id))return;
    const child=state.child?.parent_run_id===state.run.id?state.child:null;
    if(action==='add'&&child&&!child.compatibility?.can_create_new||action!=='add'&&!identifier(child?.id))return;
    state.busy=action==='add'?'Saving the additional test':action==='resume'?'Resuming the additional test':action==='pause'?'Requesting an additional-test pause':'Stopping the additional test';
    state.error='';render();
    try {
      state.child=await api(action==='add'?`/api/runs/${state.run.id}/multitemporal`:`/api/runs/${child.id}/${action}`,{method:'POST',body:{}});
      state.notice=action==='add'?'The additional test is saved. It starts only after every stage of this overnight revision has completed.':action==='cancel'?'The additional test is stopped. The overnight revision is unchanged.':'The additional-test request was saved; verified completed folds remain available.';
      await refresh();
    } catch(error){state.error=error.message;}
    finally{state.busy=null;render();}
  }

  async function labAction(action) {
    if(state.labBusy||!state.service||!state.labLoaded)return;
    if(action!=='start'&&!identifier(state.lab?.id))return;
    if(action==='start'&&(active(state.lab)||['queued','running'].includes(state.labPreparation?.status)))return;
    state.labBusy=action==='start'?'Saving the next experiments':action==='resume'?'Resuming the next experiments':action==='pause'?'Requesting a pause':'Stopping the next experiments';
    state.labError='';renderLab();
    try {
      if(action==='start'){
        const body={};const selected=state.labDatasetId||(state.labSource?.source_kind==='uploaded_revision'?state.labSource.dataset_id:null);
        if(identifier(selected))body.dataset_id=selected;
        if(identifier(state.run?.id)&&overnight(state.run))body.parent_run_id=state.run.id;
        const value=await api('/api/revision-lab/start',{method:'POST',body});
        if(value.run)state.lab=value.run;
        if(value.preparation)state.labPreparation=value.preparation;
      }else state.lab=await api(`/api/runs/${state.lab.id}/${action}`,{method:'POST',body:{}});
      await refreshLab();
    }catch(error){state.labError=error.message;}
    finally{state.labBusy='';render();}
  }

  async function uploadRevision(files) {
    if(!files?.length||state.labBusy||active(state.lab)||['queued','running'].includes(state.labPreparation?.status))return;
    state.labBusy='Uploading the continuous recordings';state.labError='';renderLab();
    try {
      const body=new FormData();for(const file of files)body.append('files',file);
      const value=await api('/api/revision-data/upload',{method:'POST',body,form:true});
      if(value.preparation)state.labPreparation=value.preparation;
      if(value.dataset&&identifier(value.dataset.id))state.labDatasetId=value.dataset.id;
      await refreshLab();
    }catch(error){state.labError=error.message;}
    finally{state.labBusy='';$('revision-files').value='';renderLab();}
  }

  document.addEventListener('click',event=>{
    const button=event.target.closest('[data-action]');
    if (!button || button.disabled) return;
    const action=button.dataset.action;
    if (action==='start') void start();
    else if (action==='finish-without-10hz') void finishWithout10Hz();
    else if (action==='pause') void pause();
    else if (action==='reconnect') void connect();
    else if (action==='upload' && !state.busy && !(currentActive() && overnight(currentActive()))) $('dataset-file').click();
    else if (action==='view-run') void viewRun(button.dataset.run);
    else if (action==='new-run') void newRun();
    else if (action==='temporal-add') void temporalAction('add');
    else if (action==='temporal-pause') void temporalAction('pause');
    else if (action==='temporal-resume') void temporalAction('resume');
    else if (action==='temporal-cancel') void temporalAction('cancel');
    else if (action==='lab-start') void labAction('start');
    else if (action==='lab-pause') void labAction('pause');
    else if (action==='lab-resume') void labAction('resume');
    else if (action==='lab-cancel') void labAction('cancel');
    else if (action==='lab-upload'&&!state.labBusy) $('revision-files').click();
  });
  $('dataset-file').addEventListener('change',event=>void upload(event.target.files[0]));
  $('revision-files').addEventListener('change',event=>void uploadRevision(event.target.files));
  window.addEventListener('focus',()=>{if(!state.busy&&state.service&&state.overview)void refresh().then(render).catch(error=>{state.error=error.message;render();});});
  // Read-only state is useful for support and browser regressions; no action hook.
  window.OvernightStudio={getState:()=>JSON.parse(JSON.stringify({ready:!!state.service&&!!state.overview,busy:state.busy,dataset:state.dataset,plan:state.plan,run:state.run,child:state.child,activeRun:state.activeRun,error:state.error,lab:state.lab,labSource:state.labSource,labPreparation:state.labPreparation,labDatasetId:state.labDatasetId,labBusy:state.labBusy,labError:state.labError}))};
  void connect();
})();
