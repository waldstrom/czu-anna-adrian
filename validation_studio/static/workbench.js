/* Progressive scientific experiments. Scheduling controls never alter frozen fits. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  if (!$('workbench')) return;
  const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const arr = value => Array.isArray(value) ? value : [];
  const ident = value => typeof value === 'string' && /^[a-f0-9]{32}$/.test(value);
  const active = value => ['running','queued','starting','pausing','cancelling','waiting'].includes(value?.status);
  const resumable = value => ['overnight','revision_lab','multitemporal','workbench'].includes(value?.kind);
  const busyPreparation = value => ['running','queued'].includes(value?.status);
  const stoppedPreparation = value => ['failed','interrupted'].includes(value?.status);
  const labels = {screen_only:'Screen only',pending:'Pending',not_requested:'Not queued',queued:'Queued',waiting:'Waiting',running:'Running',completed:'Complete',partial:'Partial CV',paused:'Paused',pausing:'Pausing',skipped:'Skipped',failed:'Needs attention',needs_attention:'Needs attention',cancelled:'Stopped',interrupted:'Interrupted',blocked:'Blocked',ready:'Ready',deferred:'Deferred'};
  const decisionLabels = {undecided:'Not reviewed',promising:'Promising direction',not_supported:'No benefit observed',inconclusive:'Inconclusive / discuss with Anna'};
  const pill = status => `<span class="pill ${esc(status || 'neutral')}">${esc(labels[status] || status || 'Ready')}</span>`;
  const date = value => {const d=new Date(value);return value && Number.isFinite(d.getTime()) ? d.toLocaleString(undefined,{month:'short',day:'numeric',hour:'2-digit',minute:'2-digit'}) : '';};
  const count = value => Number.isFinite(Number(value)) ? Number(value).toLocaleString() : '—';
  const percent = value => value != null && Number.isFinite(Number(value)) ? `${(100*Number(value)).toFixed(1)}%` : 'n/a';
  const score = value => value != null && Number.isFinite(Number(value)) ? Number(value).toFixed(3) : 'n/a';
  const state = {token:'',ready:false,overview:null,run:null,selectedRunId:null,followLatest:true,legacy:null,legacyInitialized:false,filter:'hypothesis',selected:new Set(),selectionInitialized:false,busy:'Connecting',error:'',notice:'',poll:null,refreshing:false,report:null,reportRevision:'',reportAuto:true,awaitPreparation:null,uploadPreparation:null,pendingDatasetId:null,instanceMismatch:false,drafts:new Map(),lastList:'',initializedSettings:false};

  async function api(path,{method='GET',body,form=false}={}) {
    const headers={};
    if(method!=='GET')headers['x-studio-token']=state.token;
    if(body!==undefined&&!form)headers['Content-Type']='application/json';
    let response;
    try {response=await fetch(path,{method,headers,cache:'no-store',body:body===undefined?undefined:form?body:JSON.stringify(body)});}
    catch(_){throw Error('Studio is not reachable. Keep the launcher running and reconnect. Saved experiment results are retained.');}
    let value;
    try{value=await response.json();}catch(_){throw Error(`Studio returned an unreadable response (${response.status}). Open startup diagnostics to check the local service.`);}
    if(!response.ok){const d=value.detail??value;throw Error(typeof d==='string'?d:d.message||JSON.stringify(d));}
    return value;
  }
  function artifactUrl(path,runId=state.run?.id,view=true) {
    if(!ident(runId)||typeof path!=='string')return '';
    const clean=path.replace(/^artifacts\//,'');
    if(!clean||clean.startsWith('/')||clean.includes('\\')||clean.split('/').some(p=>!p||p==='.'||p==='..'))return '';
    return `/api/runs/${runId}/${view?'view':'files'}/${clean.split('/').map(encodeURIComponent).join('/')}`;
  }
  const catalog=()=>arr(state.overview?.catalog);
  const workerBlocker=()=>arr(state.overview?.legacy_runs).find(r=>['running','starting','pausing','cancelling'].includes(r.status));
  const stages=()=>arr(state.run?.result?.stages||state.run?.plan?.stages);
  function stageById(id){return stages().find(s=>s.id===id);}
  function temporalStage(stage){return stage?.config?.validation?.strategy==='blocked_time'||/^temporal-(15|60)s$/.test(stage?.id||'');}
  function cvLabel(stage){return temporalStage(stage)?'within-animal time-block CV':'animal CV';}
  function overviewRevision(){return JSON.stringify({stages:stages().map(s=>[s.id,...['screening','cv'].map(phase=>{const p=phaseOf(s,phase),r=phaseResult(p);return [p.status,p.completed_folds,p.folds_completed,p.finished_at,p.report_html,p.partial_report_html,r.summary?.elapsed_seconds,r.summary?.outer_folds];})]),controls:state.run?.controls});}
  function controls(id){return state.run?.controls?.stages?.[id]||{};}
  function phaseOf(stage,phase){return stage?.[phase]||{status:'pending'};}
  function visibleStatus(stage,phase){const p=phaseOf(stage,phase),c=controls(stage?.id)[phase];if(p.status==='running'&&c==='pause')return 'pausing';if(p.status!=='completed'&&p.status!=='running'&&c==='skip')return 'skipped';if(p.status!=='completed'&&p.status!=='running'&&c==='pause')return 'paused';if(phase==='cv'&&p.status==='pending'&&state.run?.controls?.auto_cv===false&&!controls(stage?.id).cv_requested)return 'not_requested';return p.status||'pending';}
  function phaseResult(p){return p?.result||p?.partial_result||p?.analysis||{};}
  function phaseReport(stage,phase){const p=phaseOf(stage,phase);return p.report_html||p.partial_report_html||p.report?.report_html||p.publication?.report_html&&`${p.artifacts_path}/${p.publication.report_html}`||'';}
  function overviewPath(){const r=state.run?.result||{};return r.workbench_packet?.report_html||r.workbench_report?.report_html||r.packet?.report_html||r.report_html||'';}
  function selectedDataset(){return arr(state.overview?.datasets).find(d=>d.id===$('wb-dataset').value);}
  function continuousSource(){const ds=selectedDataset();return !ds||ds.profile?.profile_id==='red-deer-continuous-revision-v1'||ds.profile?.config?.unlabelled_policy==='context_only';}
  function eligible(item){return !item.requires_continuous||continuousSource();}
  function orderedCatalog(){const order=arr(state.run?.controls?.order).length?state.run.controls.order:stages().map(s=>s.id);const byId=new Map(catalog().map(x=>[x.id,x]));return [...order.filter(id=>byId.has(id)).map(id=>byId.get(id)),...catalog().filter(x=>!order.includes(x.id))];}
  function taskSize(item) {
    return stageById(item.id)?.classes ?? item.classes ?? (item.id==='pooled'||item.id.endsWith('-6') ? 6 : 7);
  }
  function currentItems(){
    const order=arr(state.run?.controls?.order);
    return (order.length?order:stages().map(s=>s.id)).map(id=>{
      const s=stageById(id),entry=catalog().find(item=>item.id===id);
      if(!s)return null;
      return {...entry,...s,label:s.label||entry?.label||id,archived:!entry};
    }).filter(Boolean);
  }
  function visibleItems(){
    const filter=state.filter,task=$('wb-task').value;
    const items=filter==='current'?currentItems():orderedCatalog().filter(x=>
      filter==='all'||(filter==='hypothesis'?x.default_selected:
        filter==='optional'?x.family!=='reviewer'&&!x.default_selected:x.family===filter));
    return items.filter(item=>!task||String(taskSize(item))===task);
  }
  function selectedIds(){return orderedCatalog().filter(x=>state.selected.has(x.id)&&eligible(x)).map(x=>x.id);}

  function updateOptions(element,options,value){const markup=options.map(o=>`<option value="${esc(o.value)}">${esc(o.label)}</option>`).join('');if(element.innerHTML!==markup)element.innerHTML=markup;if(options.some(o=>o.value===value))element.value=value;}
  function renderStrategy(){
    const auto=$('wb-auto-cv-new').checked,smart=$('wb-smart-cv').checked;
    const busy=busyPreparation(state.overview?.preparation);
    const n=catalog().filter(item=>item.default_selected).length;
    $('wb-start').textContent=busy?'Preparing the experiment sequence…':state.busy||
      (auto?'Run paper comparisons':'Screen paper comparisons')+(n?` · ${n} experiments`:'');
    $('wb-strategy').textContent=!continuousSource()?'Choose revised continuous data to run the paper plan. Compatible reviewer checks are available below.':
      !auto?'Screening stops before full CV. Turn on automatic CV in the saved run or request individual tests.':
      smart?'Studio runs all quick fits first, then validates the planned comparisons and up to one extra feature set across both tasks.':
      'Studio will run full CV for every selected experiment after the quick fits.';
  }
  function renderSource(){
    const overview=state.overview,selected=state.pendingDatasetId||$('wb-dataset').value;
    updateOptions($('wb-dataset'),[{value:'',label:'Latest revised continuous recordings'},...arr(overview?.datasets).map(d=>({value:d.id,label:`${d.demo?'DEMO · ':''}${d.filename} · ${date(d.created_at)}`}))],selected);
    if(state.pendingDatasetId&&$('wb-dataset').value===state.pendingDatasetId)state.pendingDatasetId=null;
    const ds=selectedDataset(),source=overview?.source||{},available=!!ds||!!source.available;
    $('wb-source-status').textContent=ds?.demo?'Synthetic demonstration':available?'Source available':'Import study data';
    $('wb-source-status').className=`pill ${ds?.demo?'paused':available?'completed':'neutral'}`;
    const rows=ds?.profile?.row_count||ds?.inspection?.row_count;
    $('wb-source-description').textContent=ds?`${ds.demo?'Synthetic data. ':''}${rows?count(rows)+' source rows. ':''}${continuousSource()?'Recorded fractional timestamps; Other / 0 supplies context only.':'Earlier source profile. Continuous-context hypotheses need the revised TXT recordings.'}`:source.available?`${source.file_count?count(source.file_count)+' source files. ':''}${source.total_bytes?(Number(source.total_bytes)/1024/1024).toFixed(0)+' MB. ':''}The importer retains source timing and provenance.`:source.message||'Import revised TXT recordings with their explanation workbook, or select registered study data.';
    const preparation=overview?.preparation,preparing=busyPreparation(preparation);
    const status=$('wb-preparation');
    status.hidden=!preparing&&!stoppedPreparation(preparation);
    if(!status.hidden){
      const name=preparation.auto_start===false?'Source import':'New analysis preparation';
      const detail=preparation.error||preparation.progress?.message||'';
      status.textContent=`${name} ${preparation.status}. ${detail}`.trim();
    }
    const disabled=!state.ready||!!state.busy||preparing;
    $('wb-start').disabled=disabled||!available||!continuousSource()||!catalog().some(x=>x.default_selected);
    $('wb-start-selected').disabled=disabled||!available||!selectedIds().length;

    $('wb-start-selected').textContent='Run selection';
    $('wb-upload').disabled=!state.ready||!!state.busy||preparing;
    $('wb-selection-count').textContent=`${selectedIds().length} selected for next run`;
    if(!state.initializedSettings&&overview?.defaults){
      const d=overview.defaults;
      $('wb-trials').value=d.trials??12;
      $('wb-inner-splits').value=d.inner_splits??3;
      $('wb-threads').value=d.threads??2;
      $('wb-screening-count').value=d.screening_animal_count??1;
      $('wb-smart-cv').checked=d.smart_cv??true;
      $('wb-auto-cv-new').checked=d.auto_cv??true;
      state.initializedSettings=true;
    }
    renderStrategy();
  }
  const decisionFor=stage=>state.run?.result?.selection?.decisions?.[stage.id];
  const deltaText=value=>value==null?'':`Δ F1 ${value>0?'+':''}${score(value)}`;
  function renderSelection(){
    const screen=state.run?.plan?.screening,ranking=arr(screen?.ranking),held=arr(screen?.animal_ids);
    $('wb-holdout').hidden=!ranking.length||!stages().some(s=>!temporalStage(s));
    if(!$('wb-holdout').hidden){
      $('wb-holdout-title').textContent=`Quick holdout · ${held.join(', ')} · View animal ranking`;
      const rows=ranking.map(r=>{
        const picked=held.includes(r.animal_id);
        return `<tr${picked?' class="wb-chosen"':''}><th scope="row">${esc(r.animal_id)}</th>
          <td>${score(r.distance)}</td><td>${count(r.classes_present)}</td>
          <td>${count(Math.round(r.labelled_seconds))}</td>
          <td>${picked?'Held out':r.eligible?'Training':'Required in training'}</td></tr>`;
      });
      $('wb-holdout-detail').innerHTML=`<p>Lower total variation means this animal’s behavior proportions are closer to the mean of the other animals. Each animal has equal weight. Training must retain all behaviors and at least two animals. The ranking uses annotations only.</p>
        <div class="wb-table-scroll"><table aria-label="Holdout distances"><thead><tr><th>Animal</th><th>Distance</th><th>Classes</th><th>Labeled seconds</th><th>Quick split</th></tr></thead>
        <tbody>${rows.join('')}</tbody></table></div>`;
    }
    const decided=stages().filter(decisionFor);
    $('wb-choices').hidden=!decided.length;
    if(!decided.length)return;
    const n=decided.filter(s=>decisionFor(s).promote).length;
    const selected=state.run.result.selection;
    const winner=selected.winner&&stageById(selected.winner);
    const signal=winner?` · ${winner.label.replace(/ · [67] classes$/,'')} selected`:'';
    $('wb-choice-title').textContent=`CV selection · ${n} of ${decided.length} qualify${signal} · View reasons`;
    $('wb-choice-detail').innerHTML=`<p>Changes are measured against Motion with the same sensors and screening targets. Selection uses the mean of the within-task Macro F1 gains. Manual queue changes appear in the control history.</p>
      <div class="wb-table-scroll"><table aria-label="Screening recommendations">
        <thead><tr><th>Experiment</th><th>Classes</th><th>Reference</th><th>Δ Macro F1</th><th>Mean Δ F1</th><th>Δ accuracy (pp)</th><th>Decision</th><th>Reason</th></tr></thead>
        <tbody>${decided.map(s=>{
          const d=decisionFor(s);
          return `<tr><th scope="row">${esc(s.label)}</th><td>${count(s.classes)}</td><td>${esc(stageById(d.reference)?.label||"—")}</td><td>${d.delta_f1==null?'—':score(d.delta_f1)}</td>
            <td>${d.mean_delta_f1==null?'—':score(d.mean_delta_f1)}</td>
            <td>${d.delta_accuracy==null?'—':(Number(d.delta_accuracy)*100).toFixed(2)}</td>
            <td>${d.promote?'Full CV':'Screen only'}</td><td>${esc(d.reason)}</td></tr>`;
        }).join('')}</tbody>
      </table></div>`;
  }
  function renderRun(){
    const run=state.run,preparation=state.overview?.preparation;
    const runs=arr(state.overview?.runs).slice();if(run&&!runs.some(x=>x.id===run.id))runs.unshift(run);
    updateOptions($('wb-run-select'),runs.length?runs.map(r=>({value:r.id,label:`${r.demo?'DEMO · ':''}${date(r.created_at)} · ${r.filename||'Study data'} · ${labels[r.status]||r.status}`})):[{value:'',label:'No workbench run yet'}],run?.id||'');
    $('wb-current-title').textContent=run?`${run.demo?'Demo · ':''}Experiment sequence · ${labels[run.status]||run.status}`:'No run selected';
    $('wb-current-source').innerHTML=run?`<div class="wb-source-meta"><strong>${esc(run.filename||run.plan?.source?.filename||'Study data')}</strong><span>Started ${esc(date(run.started_at||run.created_at))}</span><span>Updated ${esc(date(run.updated_at))}</span>${run.demo?'<strong class="wb-missing">Synthetic demonstration, not study evidence</strong>':''}</div>`:'';
    if(run){
      const ss=stages();
      const screenDone=ss.filter(s=>phaseOf(s,'screening').status==='completed').length;
      const cvDone=ss.filter(s=>phaseOf(s,'cv').status==='completed').length;
      const attempted=ss.filter(s=>['completed','failed','skipped'].includes(visibleStatus(s,'screening'))).length;
      const omitted=ss.filter(s=>['skipped','screen_only'].includes(visibleStatus(s,'cv'))&&!controls(s.id).cv_requested).length;
      const failures=ss.filter(s=>['failed','needs_attention'].includes(visibleStatus(s,'cv'))||['failed','needs_attention'].includes(visibleStatus(s,'screening')));
      let folds=0;
      for(const s of ss){
        const p=phaseOf(s,'cv'),r=phaseResult(p);
        folds+=Number(p.completed_folds??p.folds_completed??r.summary?.outer_folds??arr(r.folds).length)||0;
      }
      const message=(!active(run)&&run.error)||run.progress?.message||'The sequence is saved. Use the experiment controls below.';
      $('wb-current-progress').innerHTML=`<div class="wb-progress-counts">
        <div><strong>${screenDone} / ${ss.length}</strong><span>Quick screens · ${attempted} attempted</span></div>
        <div><strong>${cvDone} / ${ss.length-omitted}</strong><span>CV analyses complete${omitted?` · ${omitted} excluded`:''}</span></div>
        <div><strong>${count(folds)}</strong><span>Saved CV folds</span></div></div>
        <p class="wb-progress-message">${esc(message)}</p>
        ${run.compatibility?.compatible===false?`<p class="wb-unavailable">${esc(run.compatibility.reason||'This run uses earlier numerical code. Its reports are preserved.')}</p>`:''}
        ${failures.length?`<div class="wb-failures">${actionButton('show-problem',`Review ${failures.length} experiment${failures.length===1?'':'s'} needing attention ↓`,{id:failures[0].id,className:'button secondary small-button'})}</div>`:''}
        ${[run.report_refresh_error,run.result?.packet_error].filter(Boolean).map(error=>`<p class="wb-stage-error">${esc(error)}</p>`).join('')}`;
    }else $('wb-current-progress').innerHTML='<p class="small muted">Choose a source above to screen both tasks. Each report opens as soon as its fit finishes.</p>';
    renderSelection();
    const blocker=workerBlocker();if(blocker)$('wb-current-progress').innerHTML+=`<div class="wb-worker-notice"><p><strong>Earlier analysis is still ${esc(labels[blocker.status]?.toLowerCase()||blocker.status)}.</strong> ${esc(blocker.filename||blocker.kind||'Earlier study data')} shares Studio’s worker. The new sequence waits for this work to release the worker.</p><div class="wb-inline-actions">${actionButton('legacy-open','Open earlier run controls',{extra:` data-run="${esc(blocker.id)}"`,className:'button text-button small-button'})}${resumable(blocker)?actionButton('legacy-blocker-pause','Pause earlier run after current work',{disabled:!!state.busy||blocker.status==='pausing',extra:` data-run="${esc(blocker.id)}"`,className:'button secondary small-button'}):'<a href="/index.html#runs" class="button text-button small-button">Open advanced run controls ↗</a>'}</div></div>`;
    $('wb-pause').hidden=!run||!active(run);$('wb-pause').disabled=!!state.busy||run?.status==='pausing';
    $('wb-resume').hidden=!run||!['paused','interrupted','failed','needs_attention','cancelled'].includes(run.status);$('wb-resume').disabled=!!state.busy||run?.compatibility?.compatible===false;
    $('wb-auto-cv-live-label').hidden=!run;if(!state.busy)$('wb-auto-cv-live').checked=!!(run?.controls?.auto_cv??run?.plan?.options?.auto_cv??true);$('wb-auto-cv-live').disabled=!!state.busy||run?.compatibility?.compatible===false;
    const repeatable=currentItems().filter(item=>!item.archived);
    $('wb-rerun-all').hidden=!run||!repeatable.length;
    $('wb-rerun-all').disabled=!!state.busy||busyPreparation(preparation)||repeatable.some(item=>!eligible(item));
    $('wb-rerun-all').textContent=repeatable.length===stages().length?'Rerun these experiments on selected data':'Rerun available experiments on selected data';
    $('wb-download').hidden=!run||active(run);if(run)$('wb-download').href=`/api/runs/${run.id}/download`;
    $('wb-frozen-design').hidden=!run;
    if(run){const plan=run.plan||{},opts=plan.options||{},cfg=plan.config||{},screen=plan.screening||{},temporal=stages().some(temporalStage),animals=stages().some(s=>!temporalStage(s)),cohort=plan.screening_animals||plan.screening_holdout?.animals||screen.animal_ids||screen.animals||screen.heldout_animals||[];
      const values=[...(animals?[['Quick animal holdout',arr(cohort).join(', ')||'See phase reports for the frozen cohort']]:[]),...(temporal?[['Temporal screening','One fixed within-animal time-block fold; training and test may share animals']]:[]),['Quick model fitting','One fixed fit per model; no tuning'],['Full CV',`${animals?'Animal experiments: each animal held out in turn. ':''}${temporal?'Temporal checks: within-animal time-block CV with boundary exclusion.':''}`.trim()],['Trials / inner folds',`${opts.trials??cfg.tuning?.trials??plan.workload?.trials??'Recorded in plan'} / ${opts.inner_splits??cfg.validation?.inner_splits??plan.workload?.inner_folds??'Recorded in plan'}`],['Dataset SHA256',plan.source?.sha256||run.dataset?.sha256||'Recorded in source provenance'],['Interpretation','Exploratory comparison; original primary results retained']];
      $('wb-design').innerHTML='<dl class="wb-design-grid">'+values.map(([a,b])=>`<div><dt>${esc(a)}</dt><dd>${esc(b)}</dd></div>`).join('')+'</dl>';
      $('wb-history').innerHTML=arr(run.controls?.history).length?'<h3>Recorded control changes</h3><ol class="wb-control-history">'+arr(run.controls.history).slice(-25).reverse().map(h=>`<li>${esc(date(h.at||h.timestamp||h.created_at))} · ${esc(h.stage_id||'Queue')} ${esc(h.phase||'')} · ${esc(h.action||h.decision||'Control updated')}${h.note?' · '+esc(h.note):''}</li>`).join('')+'</ol>':'<p class="small muted">Pause, skip, priority changes and review notes are recorded with this run.</p>';
    }
  }
  function actionButton(action,title,{id='',phase='',disabled=false,extra='',className='button text-button'}={}){return `<button class="${className}" data-wb-action="${action}"${id?` data-stage="${esc(id)}"`:''}${phase?` data-phase="${phase}"`:''}${disabled?' disabled':''}${extra}>${esc(title)}</button>`;}
  function renderPhase(item,stage,phase){
    const temporal=temporalStage(stage||item);
    if(!stage)return `<div class="wb-phase"><div class="wb-phase-head"><span class="wb-mobile-phase-label">${phase==='screening'?'Quick screen':'Full CV'}</span>${pill('not_requested')}</div><div class="wb-phase-body">${phase==='screening'?(temporal?'One fixed within-animal time-block fold.':'Fixed settings, shared animal holdout.'):(temporal?'Tuned within-animal time-block CV.':'Tuned animal holdouts, saved separately.')}</div></div>`;
    const p=phaseOf(stage,phase),r=phaseResult(p),status=visibleStatus(stage,phase),model=r.metrics?.xgboost||r.metrics?.random_forest,pooled=model?.pooled,report=phaseReport(stage,phase),running=arr(pooled?.per_class).find(x=>x.label==='Running'),animals=arr(r.folds).flatMap(f=>arr(f.test_animals));
    const foldCount=p.completed_folds??p.folds_completed??r.summary?.outer_folds??arr(r.folds).length;
    let body=pooled?`<div class="wb-phase-score"><b>${score(pooled.macro_f1)}</b><span>Macro F1${item.classes===6||stage.classes===6?' · 6 classes':''}</span></div><div class="wb-phase-support">${count(pooled.n_windows)} evaluated windows${phase==='cv'?` · ${count(foldCount)} folds`:''}${running?`<br>Running: recall ${percent(running.recall)} · precision ${percent(running.precision)} · n=${count(running.support)}`:''}</div>`:phase==='cv'&&foldCount?`${count(foldCount)} completed folds saved.`:status==='running'?esc(p.progress?.message||'Computing this experiment…'):status==='not_requested'?'Start CV when you are ready.':status==='skipped'?'Skipped by a recorded control decision.':status==='paused'?'Saved work is retained. Resume when ready.':phase==='screening'?'One fit, fixed model parameters.':'Waiting until all quick screens are attempted.';
    if(pooled&&r.metrics?.xgboost&&r.metrics?.random_forest) {
      body=`<div class="wb-phase-score"><b>${score(r.metrics.xgboost.pooled?.macro_f1)}</b><span>XGBoost · Macro F1</span></div>
        <div class="wb-phase-score"><b>${score(r.metrics.random_forest.pooled?.macro_f1)}</b><span>Random Forest · Macro F1</span></div>
        <div class="wb-phase-support">${count(pooled.n_windows)} evaluated windows${phase==='cv'?` · ${count(foldCount)} folds`:''}</div>`;
    }
    if(phase==='cv'){
      const decision=decisionFor(stage);
      if(status==='screen_only')body=controls(item.id).cv_requested?'Requested manually.':'Available for manual CV.';
      if(decision?.reason)body+=`<div class="wb-rationale">${decision.delta_f1==null?'':`<strong>${deltaText(decision.delta_f1)}</strong> · `}${esc(decision.reason)}</div>`;
      const bundle=finalBundle(stage);
      if(bundle)body+=`<a class="wb-bundle-link" href="${esc(bundle.url)}" download="${esc(bundle.filename)}">Final models · ZIP ↓</a>`;
    }
    if(phase==='screening'&&animals.length)body+=`<div class="wb-phase-support">${temporal?'Evaluated animals (within-animal split)':'Held out'}: ${esc([...new Set(animals)].join(', '))}</div>`;
    if(temporal)body+=`<div class="wb-phase-support">${phase==='screening'?'Fixed time-block screening':'Within-animal time-block CV'} · ${esc(stage.config?.validation?.block_seconds||(/15s$/.test(item.id)?15:60))}s blocks · ${esc(stage.config?.validation?.gap_seconds??3)}s gap</div>`;
    const incompatible=state.run?.compatibility?.compatible===false;const buttons=[];if(report)buttons.push(actionButton('report',phase==='cv'&&p.status!=='completed'?'Open partial CV':'Open page',{id:item.id,phase,className:'button secondary'}));
    if(status==='running'||status==='pending'||status==='queued'||status==='waiting')buttons.push(actionButton('stage-pause','Pause',{id:item.id,phase,disabled:!!state.busy}));
    if(phase==='cv'&&arr(state.run?.recoverable_cv).includes(item.id)){
      body+='<div class="wb-phase-support">'+(active(state.run)?'Pause the queue to verify saved folds and recover this report.':'Verify saved files and finish the report without refitting.')+'</div>';
      buttons.push(actionButton('recover-cv',state.busy==='Recovering '+item.id?'Verifying saved folds…':'Recover saved CV',{id:item.id,phase,disabled:!!state.busy||active(state.run),className:'button secondary'}));
    }else if(['paused','failed','interrupted','cancelled','skipped','needs_attention'].includes(status))buttons.push(actionButton('stage-resume',status==='failed'?'Retry':'Resume',{id:item.id,phase,disabled:!!state.busy||incompatible}));
    if(phase==='cv'&&['pending','not_requested','skipped','paused','screen_only'].includes(status))buttons.push(actionButton('queue-cv','Run CV',{id:item.id,phase,disabled:!!state.busy||incompatible}));
    if(!incompatible&&!['completed','skipped','pausing','screen_only'].includes(status))buttons.push(actionButton('stage-skip','Skip',{id:item.id,phase,disabled:!!state.busy}));
    return `<div class="wb-phase"><div class="wb-phase-head"><span class="wb-mobile-phase-label">${phase==='screening'?'Quick screen':'Full CV'}</span>${pill(status)}</div><div class="wb-phase-body">${body}</div>${(p.error||p.publication_error)?`<p class="wb-stage-error">${esc(p.error||p.publication_error)}</p>`:''}<div class="wb-phase-actions">${buttons.join('')}</div></div>`;
  }
  function renderExperiments(){
    $('wb-show-current').hidden=!state.run;
    $('wb-show-optional').hidden=!catalog().some(x=>x.family!=='reviewer'&&!x.default_selected);
    const items=visibleItems(),order=arr(state.run?.controls?.order).length?state.run.controls.order:stages().map(s=>s.id);
    const html=items.length?'<div class="wb-table-head"><span>Experiment</span><span>Quick screening</span><span>Full cross-validation</span><span>Order / rerun</span></div>'+items.map(item=>{
      const stage=stageById(item.id),c=controls(item.id),draft=state.drafts.get(item.id)||{},can=!item.archived&&eligible(item),index=order.indexOf(item.id),features=stage?.features??item.features,classes=taskSize(item);
      return `<article class="wb-experiment" data-experiment="${esc(item.id)}"><div class="wb-experiment-main"><div class="wb-experiment-title"><input type="checkbox" id="wb-choose-${esc(item.id)}" data-wb-select="${esc(item.id)}" ${state.selected.has(item.id)&&can?'checked':''} ${can?'':'disabled'} aria-label="Select ${esc(item.label)} for the next run"><div><h3><label for="wb-choose-${esc(item.id)}">${esc(item.label)}</label></h3><p class="wb-experiment-description">${esc(item.description||stage?.description||'')}</p><p class="wb-experiment-meta">${features?`${count(features)} features · `:''}${classes&&!item.label.endsWith(` · ${classes} classes`)?`${count(classes)} classes · `:''}${item.family==='reviewer'?'Reviewer sensitivity':'Hypothesis experiment'}</p>${item.archived?'<p class="wb-unavailable">Archived experiment. Saved results remain available.</p>':!can?'<p class="wb-unavailable">Requires the revised continuous TXT dataset.</p>':''}</div></div>${renderPhase(item,stage,'screening')}${renderPhase(item,stage,'cv')}<div class="wb-row-tools"><div class="wb-stage-order">${actionButton('move-up','↑',{id:item.id,disabled:!!state.busy||index<1,className:'wb-order-button',extra:` aria-label="Move ${esc(item.label)} earlier"`})}${actionButton('move-down','↓',{id:item.id,disabled:!!state.busy||index<0||index>=order.length-1,className:'wb-order-button',extra:` aria-label="Move ${esc(item.label)} later"`})}</div>${actionButton('rerun',stage?'Rerun':'Run test',{id:item.id,disabled:!!state.busy||!can||busyPreparation(state.overview?.preparation),className:'button secondary small-button'})}</div></div>${stage?`<details class="wb-decision" data-wb-editor="${esc(item.id)}"><summary>Review with Anna · <span class="wb-decision-label">${esc(decisionLabels[c.decision]||decisionLabels.undecided)}</span>${c.note?' · note saved':''}</summary><div class="wb-decision-editor"><label>Interpretation<select data-wb-decision="${esc(item.id)}">${Object.entries(decisionLabels).map(([v,l])=>`<option value="${v}" ${(draft.decision??c.decision??'undecided')===v?'selected':''}>${l}</option>`).join('')}</select></label><label>Scientific note<textarea data-wb-note="${esc(item.id)}" maxlength="4000" placeholder="Class support, tradeoffs, next question…">${esc(draft.note??c.note??'')}</textarea></label>${actionButton('save-decision','Save review',{id:item.id,disabled:!!state.busy,className:'button secondary small-button'})}</div></details>`:''}</article>`;
    }).join(''):'<p class="wb-empty">No experiments are available in this group.</p>';
    const editing=document.activeElement?.closest?.('[data-wb-editor]')&&state.lastList;
    if(html!==state.lastList&&!editing){const open=[...document.querySelectorAll('.wb-decision[open]')].map(e=>e.dataset.wbEditor);$('wb-experiment-list').innerHTML=html;for(const el of document.querySelectorAll('.wb-decision'))if(open.includes(el.dataset.wbEditor))el.open=true;state.lastList=html;}
    for(const el of document.querySelectorAll('[data-wb-action="filter"]')){const current=el.dataset.filter===state.filter;el.classList.toggle('is-active',current);el.setAttribute('aria-pressed',String(current));}
  }
  function renderLegacy(){
    const runs=arr(state.overview?.legacy_runs),old=$('wb-legacy-select').value;
    updateOptions($('wb-legacy-select'),[{value:'',label:'Choose a saved run'},...runs.map(r=>({value:r.id,label:`${date(r.created_at)} · ${r.filename||r.kind||'Earlier analysis'} · ${labels[r.status]||r.status}`}))],state.legacy?.id||old);
    if(!state.legacy){$('wb-legacy-evidence').innerHTML='<p class="muted">Earlier source data and results remain attached to their original runs. Select a run to inspect its pages here, or use Reviewer checks to rerun analyses on the selected data.</p>';return;}
    const run=state.legacy,r=run.result||{},ss=arr(r.stages||r.scenarios||run.plan?.stages),packet=r.revision_packet||r.temporal_context_packet||r.next_tests_packet||r.publication||{};
    let out=`<p class="small"><strong>${esc(run.filename||'Earlier study data')}</strong> · ${esc(run.kind)} · ${pill(run.status)}${run.demo?' · Synthetic demonstration':''}</p>`;
    const report=packet.report_html||r.report_html;out+=`<div class="wb-inline-actions">${report?actionButton('legacy-report','Open saved overview',{extra:` data-path="${esc(report)}"`,className:'button secondary small-button'}):''}${active(run)&&resumable(run)?actionButton('legacy-pause','Pause after current work',{className:'button text-button small-button'}):['paused','failed','interrupted','needs_attention'].includes(run.status)&&resumable(run)?actionButton('legacy-resume','Resume saved run',{className:'button text-button small-button'}):''}</div>`;
    if(active(run)&&!resumable(run))out+='<p class="small muted">This analysis uses advanced run controls; it does not support pause and resume.</p><a href="/index.html#runs" class="small">Open advanced run controls ↗</a>';
    out+='<div class="wb-legacy-stages">'+ss.map(s=>{const p=s.report_html||s.publication?.report_html&&`${s.artifacts_path||'stages/'+s.id}/${s.publication.report_html}`;const mapped=catalog().find(x=>x.id===s.id);return `<div class="wb-legacy-stage"><div><h3>${esc(s.label||s.id)} ${pill(s.status)}</h3>${p?actionButton('legacy-report','Open saved page',{extra:` data-path="${esc(p)}"`,className:'button text-button small-button'}):'<span class="small muted">No completed page available.</span>'}</div>${mapped?actionButton('rerun','Rerun on selected data',{id:mapped.id,disabled:!!state.busy||!eligible(mapped),className:'button secondary small-button'}):''}</div>`;}).join('')+'</div>';
    if(!ss.length&&!report)out+='<p class="small muted">The advanced workspace contains this run’s files and controls.</p><a href="/index.html#runs" class="small">Open advanced workspace ↗</a>';
    $('wb-legacy-evidence').innerHTML=out;
  }
  const paperPacket=()=>state.run?.result?.workbench_packet?.paper;
  const paperPath=()=>paperPacket()?.report_html;
  function finalBundle(stage){
    const cv=stage.cv,inference=cv?.result?.inference;
    if(cv?.status!=='completed'||!cv.verified||cv.integrity_failure||!cv.artifacts_path||!inference?.archive)return null;
    const url=artifactUrl(`${cv.artifacts_path}/${inference.archive}`,state.run.id,false);
    if(!url)return null;
    return {
      url,stage,sha:inference.sha256,
      filename:`deer-${state.run.id.slice(0,8)}-${stage.id}.zip`,
      models:arr(inference.models).map(x=>x==='random_forest'?'Random Forest':x==='xgboost'?'XGBoost':x)
    };
  }
  function renderExports(){
    const packet=paperPacket(),bundles=stages().map(finalBundle).filter(Boolean);
    const table=artifactUrl(paperPath());
    $('wb-exports').hidden=!table&&!bundles.length;
    $('wb-paper').hidden=!table;
    if($('wb-exports').hidden)return;
    const links=[];
    if(table){
      links.push(actionButton('paper','View table',{className:'button primary small-button'}));
      links.push(`<a class="button secondary small-button" href="${esc(table)}" target="_blank" rel="noopener">Full page ↗</a>`);
      for(const key of ['csv','json']){
        const url=artifactUrl(packet[key],state.run.id,false);
        if(url)links.push(`<a class="button text-button small-button" href="${esc(url)}" download>${key.toUpperCase()} ↓</a>`);
      }
    }
    const markup=links.join('');
    if($('wb-export-links').innerHTML!==markup)$('wb-export-links').innerHTML=markup;
    $('wb-exports-title').textContent=table?`${count(packet.completed)} of ${count(packet.total)} model rows complete${packet.screen_only?` · ${count(packet.screen_only)} screening only`:''}`:'Final models';
    $('wb-export-summary').textContent=table?`${state.run.demo?'Synthetic demonstration. ':''}Only completed animal CV contributes scores. Compare models within each label task. Intervals use animal resampling. Paired tests use Holm correction across planned contrasts.`:'';
    $('wb-bundles').hidden=!bundles.length;
    $('wb-bundles-title').textContent=`Final models · ${count(bundles.length)} inference bundle${bundles.length===1?'':'s'}`;
    const groups=[...new Set(bundles.map(b=>b.stage.classes))].sort((a,b)=>b-a);
    const downloads=groups.map(classes=>`<section><h3>${count(classes)} classes</h3>${bundles.filter(b=>b.stage.classes===classes).map(b=>`
        <div class="wb-bundle">
          <div><span>${esc(b.stage.label)}</span><small>${esc(b.models.join(' + '))}${b.sha?` · SHA256 ${esc(b.sha.slice(0,12))}…`:''}</small></div>
          <a class="button secondary small-button" href="${esc(b.url)}" download="${esc(b.filename)}" aria-label="Download ${esc(b.stage.label)} inference archive">ZIP ↓</a>
        </div>`).join('')}</section>`).join('');
    if($('wb-bundles-list').innerHTML!==downloads)$('wb-bundles-list').innerHTML=downloads;
  }
  function reportRevision(path){
    if(path===overviewPath())return overviewRevision();
    if(path===paperPath())return JSON.stringify([paperPacket(),stages().map(s=>[s.cv?.status,s.cv?.finished_at,s.cv?.completed_folds])]);
    return '';
  }
  function openReport(path,title,runId=state.run?.id,{scroll=true,automatic=false,force=false}={}){
    const url=artifactUrl(path,runId);if(!url)return;
    const key=`${runId}:${path}`;if(state.report?.key!==key||force){$('wb-report-frame').src=url;state.report={key,path,title,runId,url};}state.reportRevision=runId===state.run?.id?reportRevision(path):'';
    state.reportAuto=automatic;$('wb-report-frame').hidden=false;$('wb-report-empty').hidden=true;$('wb-report-open').hidden=false;$('wb-report-open').href=url;$('wb-report-refresh').hidden=false;$('wb-report-title').textContent=title;$('wb-report-title').classList.add('wb-report-active-title');
    $('wb-report-context').textContent=`${runId===state.run?.id?state.run?.filename||'Current study data':state.legacy?.filename||'Earlier study data'} · ${/screening\//.test(path)?(/\/temporal-(15|60)s\//.test(path)?'Quick exploratory result: one within-animal time-block fold. Interpret alongside class support.':'Quick exploratory result. Fixed settings; interpret alongside class support.'): /cv\//.test(path)?(/\/temporal-(15|60)s\//.test(path)?'Within-animal time-block CV. This estimates within-animal temporal performance.':'Animal CV evidence has its own fold status. See completed animals and limitations.'):'Saved comparison page. Each phase retains its own data and evaluation design.'}`;
    if(path===paperPath()&&runId===state.run?.id){
      $('wb-report-context').textContent=`${state.run.filename||'Current study data'} · Paired comparisons within each task. Planned and exploratory rows are identified separately.`;
    }
    if(scroll)$('wb-report-panel').scrollIntoView({block:'start'});
  }
  function renderReport(){
    const path=overviewPath(),paper=paperPath();
    $('wb-overview').hidden=!path;
    if((!state.report||state.reportAuto)&&paper&&paperPacket().completed>0&&state.report?.path!==paper){
      openReport(paper,'Paper comparisons',state.run.id,{scroll:false,automatic:true});
    }else if(!state.report&&path){
      openReport(path,'Experiment comparison overview',state.run.id,{scroll:false,automatic:true});
    }else if(state.report&&state.report.runId===state.run?.id){
      const revision=reportRevision(state.report.path);
      if(revision&&revision!==state.reportRevision){
        $('wb-report-frame').src=state.report.url;
        state.reportRevision=revision;
      }
    }
    if(!state.report){
      const first=stages().find(s=>phaseReport(s,'screening'));
      if(first)openReport(phaseReport(first,'screening'),`${first.label} · quick screening`,state.run.id,{scroll:false,automatic:true});
    }
  }
  function switchRun(){
    state.drafts.clear();
    state.lastList='';
    state.filter='current';
    $('wb-task').value='';
    // A new run must never inherit a previous run’s evidence or review notes.
    state.report=null;
    state.reportRevision='';
    $('wb-report-frame').hidden=true;
    $('wb-report-open').hidden=true;
    $('wb-report-refresh').hidden=true;
    $('wb-report-empty').hidden=false;
    $('wb-report-title').textContent='Comparison pages appear here';
    $('wb-report-context').textContent='The overview updates as each experiment finishes.';
  }
  const activityTime=new Intl.DateTimeFormat(undefined,{
    year:'numeric',month:'short',day:'numeric',hour:'2-digit',minute:'2-digit',second:'2-digit',
  });
  const activityName=value=>String(value||'').replace(/[_-]+/g,' ');
  function activityRow(event){
    const time=new Date(event.at),valid=event.at&&Number.isFinite(time.getTime());
    const severity=['error','warning'].includes(event.level)?event.level:'';
    const stage=activityName(event.stage),heading=[severity,stage].filter(Boolean).join(' · ');
    const context=[];
    if(event.completed!=null&&event.total!=null)context.push(count(event.completed)+' / '+count(event.total));
    for(const [key,value] of Object.entries(event)){
      if(['at','message','stage','level'].includes(key)||value==null||value===''||typeof value==='object')continue;
      if(['completed','total'].includes(key)&&event.completed!=null&&event.total!=null)continue;
      context.push(activityName(key)+' '+(typeof value==='number'?count(value):value));
    }
    return `<div class="wb-event wb-event-${severity||'info'}"><time${valid?` datetime="${esc(event.at)}"`:''}>${valid?esc(activityTime.format(time)):'Time unavailable'}</time><div>${heading?`<strong>${esc(heading)} · </strong>`:''}<span class="wb-event-message">${esc(event.message)}</span>${context.length?`<small>${esc(context.join(' · '))}</small>`:''}</div></div>`;
  }
  function activityPanel(scope){
    const panel=$('wb-'+scope+'-activity'),list=$('wb-'+scope+'-events'),follow=$('wb-'+scope+'-follow'),note=$('wb-'+scope+'-note');
    const consolePanel=scope==='runs'?$('wb-worker-console'):null;
    let currentId=null,latestSubject=null,pending=null,keys=[],failed=false,hasJournal=false,terminalRevision=null;
    follow.addEventListener('change',()=>{if(follow.checked)list.scrollTop=list.scrollHeight;});
    list.addEventListener('scroll',()=>{if(list.scrollHeight-list.clientHeight-list.scrollTop>8)follow.checked=false;});
    function showRows(events){
      const next=events.map(event=>JSON.stringify(event));
      // Retain matching DOM nodes as the server's bounded history advances.
      let cut=next.length?keys.indexOf(next[0]):-1;
      if(cut<0||!keys.slice(cut).every((key,index)=>next[index]===key))cut=keys.length;
      const shared=keys.length-cut;
      if(!cut&&shared===next.length)return;
      const oldTop=list.scrollTop;
      const removed=Array.from(list.children).slice(0,cut);
      const removedHeight=follow.checked?0:removed.reduce((height,row)=>height+row.offsetHeight,0);
      for(const row of removed)row.remove();
      if(shared<next.length)list.insertAdjacentHTML('beforeend',events.slice(shared).map(activityRow).join(''));
      list.scrollTop=follow.checked?list.scrollHeight:Math.max(0,oldTop-removedHeight);
      keys=next;
    }
    function showConsole(output,hasFailed){
      if(!consolePanel)return;
      const pre=$('wb-worker-output'),text=String(output||'').slice(-16384);
      if(text!==pre.textContent){
        const top=pre.scrollTop,pinned=top+pre.clientHeight>=pre.scrollHeight-8;
        pre.textContent=text;
        pre.scrollTop=pinned?pre.scrollHeight:top;
      }
      if(hasFailed&&text&&!failed)consolePanel.open=true;
      consolePanel.hidden=!text;
      failed=Boolean(hasFailed&&text);
    }
    function showNote(message){
      note.hidden=!message;
      if(note.textContent!==message)note.textContent=message;
    }
    return function update(subject,poll,force){
      latestSubject=subject;
      const id=subject?.id||null,changed=id!==currentId;
      if(changed){
        currentId=id;pending=null;keys=[];failed=false;hasJournal=false;terminalRevision=null;
        const history=$('wb-'+scope+'-history');
        history.hidden=!ident(id);
        if(ident(id))history.href=`/api/workbench/activity/${scope}/${id}/history.txt`;
        else history.removeAttribute('href');
        list.textContent='';follow.checked=true;showNote('');
        if(consolePanel){consolePanel.open=false;showConsole('',false);}
      }
      panel.hidden=!id;
      if(!id||(!changed&&!poll))return;
      const isFailure=['failed','interrupted','needs_attention'].includes(subject.status);
      if(!hasJournal){
        const progress=subject.progress||{},events=[];
        if(progress.message)events.push({at:subject.updated_at,stage:progress.stage,message:progress.message,completed:progress.completed,total:progress.total});
        if(subject.error)events.push({at:subject.finished_at||subject.updated_at,level:'error',message:subject.error});
        showRows(events);
        showNote(events.length?'':'Waiting for recorded activity…');
      }
      if(subject.logs)showConsole(subject.logs,isFailure);
      const revision=active(subject)?null:JSON.stringify([subject.status,subject.updated_at,subject.finished_at,subject.error,subject.logs]);
      if(!ident(id)||pending||(!force&&revision&&revision===terminalRevision))return;
      const request={};
      pending=request;
      api(`/api/workbench/activity/${scope}/${id}`).then(result=>{
        if(pending!==request)return;
        if(result.id!==id||result.scope!==scope||!Array.isArray(result.events))throw Error('Invalid activity log response.');
        if(result.events.length){hasJournal=true;showRows(result.events.slice(-160));}
        showConsole(result.worker_log||subject.logs,isFailure);
        showNote(result.truncated?'Showing the latest 160 events.':keys.length?'':'No activity recorded yet.');
        terminalRevision=revision;
      }).catch(()=>{
        if(pending===request)showNote('The activity log could not be refreshed.');
      }).finally(()=>{
        if(pending!==request)return;
        pending=null;
        if(latestSubject?.status!==subject.status)update(latestSubject,true,false);
      });
    };
  }
  const preparationActivity=activityPanel('preparations'),runActivity=activityPanel('runs');
  function render(pollActivity=false,forceActivity=false){
    $('wb-error').hidden=!state.error;$('wb-error').textContent=state.error;$('wb-reconnect').hidden=state.ready||state.instanceMismatch;$('wb-notice').hidden=!state.notice;$('wb-notice').textContent=state.notice;
    $('wb-connection').textContent=state.ready?'Local service ready':'Connection needed';$('wb-connection').className=`pill ${state.ready?'completed':'neutral'}`;
    if(state.run?.id&&state.visibleRun!==state.run.id){
      switchRun();
      state.visibleRun=state.run.id;
    }
    renderSource();renderRun();renderExports();renderExperiments();renderLegacy();renderReport();
    preparationActivity(state.overview?.preparation,pollActivity,forceActivity);runActivity(state.run,pollActivity,forceActivity);
  }
  async function refresh(forceActivity=false){
    if(state.refreshing||state.instanceMismatch||!state.token)return;state.refreshing=true;
    try{const data=await api('/api/workbench');state.overview=data;
      if(state.uploadPreparation&&data.preparation?.id===state.uploadPreparation&&data.preparation.status==='completed'&&ident(data.preparation.dataset_id)){state.pendingDatasetId=data.preparation.dataset_id;state.uploadPreparation=null;state.awaitPreparation=null;state.notice='The uploaded data are registered and selected for the next run.';}
      if(!state.selectionInitialized&&arr(data.catalog).length){state.selected=new Set(data.catalog.filter(x=>x.default_selected).map(x=>x.id));state.selectionInitialized=true;}
      let selected=state.selectedRunId;
      if(state.awaitPreparation&&data.preparation?.id===state.awaitPreparation){
        if(stoppedPreparation(data.preparation)){
          state.awaitPreparation=null;state.uploadPreparation=null;state.notice='';
        }else if(data.preparation.status==='completed'&&ident(data.preparation.run_id)){
          selected=data.preparation.run_id;state.selectedRunId=selected;state.followLatest=false;state.awaitPreparation=null;
          state.notice='The experiment plan is saved.';
        }
      }
      if(!selected&&state.followLatest&&data.run)selected=data.run.id;
      if(selected){state.run=data.run?.id===selected?data.run:await api(`/api/runs/${selected}`);state.selectedRunId=selected;}
      if(!state.legacyInitialized&&arr(data.legacy_runs).length){const first=workerBlocker()||data.legacy_runs[0];state.legacy=await api(`/api/runs/${first.id}`);state.legacyInitialized=true;}
      if(state.legacy){const latest=arr(data.legacy_runs).find(x=>x.id===state.legacy.id);if(latest&&latest.updated_at!==state.legacy.updated_at)state.legacy=await api(`/api/runs/${state.legacy.id}`);}
      state.ready=!!state.token;
    }finally{state.refreshing=false;render(true,forceActivity);}
  }
  function schedule(){clearTimeout(state.poll);state.poll=setTimeout(async()=>{try{await refresh();}catch(error){state.error=error.message;state.ready=false;render();}finally{schedule();}},active(state.run)||busyPreparation(state.overview?.preparation)?2500:10000);}
  async function connect(){state.busy='Connecting';try{const b=await api('/api/bootstrap');state.token=b.session_token;const expected=new URLSearchParams(location.search).get('studio_instance');if(expected&&b.service?.instance_id&&expected!==b.service.instance_id){state.instanceMismatch=true;state.token='';state.ready=false;throw Error('This page belongs to another Studio instance. Open the ready URL printed by the current launcher to use the intended data and run workspace.');}state.instanceMismatch=false;state.ready=!!state.token;const id=new URLSearchParams(location.search).get('workbench_run');if(ident(id)){state.selectedRunId=id;state.followLatest=false;}await refresh();state.error='';}catch(error){state.error=error.message;state.ready=false;}finally{state.busy='';render();schedule();}}
  async function perform(message,fn){if(state.busy)return;state.busy=message;state.error='';state.notice='';render();try{await fn();await refresh();}catch(error){state.error=error.message;}finally{state.busy='';render();schedule();}}
  function settings(){const inputs=[['screening_animal_count','wb-screening-count',1,3],['trials','wb-trials',1,100],['inner_splits','wb-inner-splits',2,6],['threads','wb-threads',1,256]],out={};for(const [key,id,min,max]of inputs){const v=Number($(id).value);if(!Number.isInteger(v)||v<min||v>max)throw Error(`${$(id).closest('label')?.textContent.trim()||key} must be a whole number between ${min} and ${max}.`);out[key]=v;}return out;}
  async function start(ids,{fresh=false}={}){
    if(state.busy||!state.ready||busyPreparation(state.overview?.preparation))return;
    const chosen=ids||catalog().filter(x=>x.default_selected).map(x=>x.id);if(!chosen.length)return;
    await perform('Starting preparation',async()=>{const body={...settings(),experiment_ids:chosen,auto_cv:$('wb-auto-cv-new').checked,smart_cv:$('wb-smart-cv').checked,fresh_run:fresh,request_id:crypto.randomUUID().replace(/-/g,'')};if(ident($('wb-dataset').value))body.dataset_id=$('wb-dataset').value;if(ident(state.run?.id))body.parent_run_id=state.run.id;
      const value=await api('/api/workbench/start',{method:'POST',body});if(value.run){state.run=value.run;state.selectedRunId=value.run.id;state.followLatest=false;state.notice='The experiment plan is saved.';}if(value.preparation){state.awaitPreparation=value.preparation.id;state.overview.preparation=value.preparation;}
    });
  }
  async function control(body){if(!ident(state.run?.id))return;await perform('Saving the control change',async()=>{state.run=await api(`/api/runs/${state.run.id}/workbench-control`,{method:'POST',body});state.notice=body.action==='skip'?'Skip recorded. Saved results remain accessible.':body.action==='decision'?'Review note saved with this experiment.':body.action==='set_auto_cv'?(body.auto_cv?'Automatic CV is enabled after the quick pass.':'Automatic CV is off. You can request CV for individual experiments.'):'Control change saved. Work already in progress stops at its next safe checkpoint.';});}
  async function globalAction(action,run=state.run){if(!ident(run?.id))return;await perform(action==='pause'?'Requesting a safe pause':'Resuming saved work',async()=>{const value=await api(`/api/runs/${run.id}/${action}`,{method:'POST',body:{}});if(run.id===state.run?.id)state.run=value;else state.legacy=value;state.notice=action==='pause'?'Pause requested. The current fit or fold is saved before the queue stops.':'Verified saved work is queued for continuation.';});}
  async function chooseRun(id){if(!ident(id))return;await perform('Opening the saved experiment sequence',async()=>{state.selectedRunId=id;state.followLatest=false;state.run=await api(`/api/runs/${id}`);state.drafts.clear();state.lastList='';const params=new URLSearchParams(location.search);params.set('workbench_run',id);history.replaceState(null,'',`${location.pathname}?${params}`);state.report=null;$('wb-report-frame').hidden=true;$('wb-report-empty').hidden=false;});}
  async function upload(files){if(!files?.length)return;await perform('Uploading the revised recordings',async()=>{const form=new FormData();for(const file of files)form.append('files',file);const value=await api('/api/revision-data/upload',{method:'POST',body:form,form:true});if(value.preparation){state.overview.preparation=value.preparation;state.awaitPreparation=value.preparation.id;state.uploadPreparation=value.preparation.id;}if(value.dataset?.id)state.pendingDatasetId=value.dataset.id;state.notice='The revised recordings are being imported. Select the registered dataset when preparation finishes, then start the experiments.';});$('wb-revision-files').value='';}

  document.addEventListener('click',event=>{
    const button=event.target.closest('[data-wb-action]');if(!button||button.disabled)return;const a=button.dataset.wbAction,id=button.dataset.stage,phase=button.dataset.phase;
    if(a==='reconnect')void connect();else if(a==='start')void start();else if(a==='start-selected')void start(selectedIds(),{fresh:true});
    else if(a==='rerun')void start([id],{fresh:true});else if(a==='rerun-all')void start(currentItems().filter(s=>!s.archived).map(s=>s.id),{fresh:true});
    else if(a==='pause-run')void globalAction('pause');else if(a==='resume-run')void globalAction('resume');
    else if(a==='stage-pause'||a==='stage-resume'||a==='stage-skip')void control({action:a.replace('stage-',''),stage_id:id,phase});
    else if(a==='queue-cv')void control({action:'queue_cv',stage_id:id});
    else if(a==='recover-cv'&&ident(state.run?.id))void perform('Recovering '+id,async()=>{
      state.run=await api(`/api/runs/${state.run.id}/workbench-recover`,{method:'POST',body:{stage_id:id}});
      state.notice='All saved CV folds verified for '+id+'. No models were refitted.'+
        (stageById(id)?.cv?.publication_error?' The evidence page is ready. Review the publication error below.':' The report is ready.');
    });
    else if(a==='move-up'||a==='move-down'){const order=(arr(state.run?.controls?.order).length?state.run.controls.order:stages().map(s=>s.id)).slice(),i=order.indexOf(id),j=i+(a==='move-up'?-1:1);if(i>=0&&j>=0&&j<order.length){[order[i],order[j]]=[order[j],order[i]];void control({action:'reorder',order});}}
    else if(a==='filter'){state.filter=button.dataset.filter;renderExperiments();}
    else if(a==='show-problem'){
      $('wb-task').value='';
      state.filter='current';
      renderExperiments();
      $('wb-choose-'+id)?.closest('.wb-experiment')?.scrollIntoView({block:'center'});
    }
    else if(a==='select-visible'){for(const x of visibleItems())if(!x.archived&&eligible(x))state.selected.add(x.id);state.lastList='';render();}
    else if(a==='clear-selection'){state.selected.clear();state.lastList='';render();}
    else if(a==='save-decision'){const editor=button.closest('[data-wb-editor]'),decision=editor.querySelector('[data-wb-decision]').value,note=editor.querySelector('[data-wb-note]').value;state.drafts.set(id,{decision,note});void control({action:'decision',stage_id:id,decision,note});}
    else if(a==='report'){const s=stageById(id);if(s)openReport(phaseReport(s,phase),`${s.label} · ${phase==='screening'?(temporalStage(s)?'quick time-block screening':'quick screening'):cvLabel(s)}`);}
    else if(a==='paper')openReport(paperPath(),'Paper comparisons',state.run?.id,{force:true});
    else if(a==='overview')openReport(overviewPath(),'Experiment comparison overview',state.run?.id,{force:true});
    else if(a==='refresh-report'&&state.report){$('wb-report-frame').src=state.report.url;state.reportRevision=reportRevision(state.report.path);}
    else if(a==='legacy-report'&&state.legacy)openReport(button.dataset.path,'Saved study report',state.legacy.id);
    else if(a==='legacy-open'&&ident(button.dataset.run))void perform('Opening earlier run controls',async()=>{state.legacy=await api(`/api/runs/${button.dataset.run}`);state.legacyInitialized=true;$('wb-legacy-title').scrollIntoView({behavior:'smooth',block:'start'});});
    else if(a==='legacy-blocker-pause'){const older=arr(state.overview?.legacy_runs).find(r=>r.id===button.dataset.run);if(older&&resumable(older))void globalAction('pause',older);}
    else if(a==='legacy-pause')void globalAction('pause',state.legacy);else if(a==='legacy-resume')void globalAction('resume',state.legacy);
    else if(a==='upload'&&!state.busy)$('wb-revision-files').click();
  });
  document.addEventListener('change',event=>{
    const t=event.target;if(t.dataset.wbSelect){if(t.checked)state.selected.add(t.dataset.wbSelect);else state.selected.delete(t.dataset.wbSelect);state.lastList='';renderSource();}
    if(t.id==='wb-dataset'){state.lastList='';render();}
    else if(t.id==='wb-task')renderExperiments();
    else if(t.id==='wb-smart-cv'||t.id==='wb-auto-cv-new')renderStrategy();
    else if(t.id==='wb-run-select')void chooseRun(t.value);
    else if(t.id==='wb-auto-cv-live')void control({action:'set_auto_cv',auto_cv:t.checked});
    else if(t.id==='wb-legacy-select'){state.legacyInitialized=true;if(!ident(t.value)){state.legacy=null;renderLegacy();return;}void perform('Opening earlier evidence',async()=>{state.legacy=await api(`/api/runs/${t.value}`);});}
  });
  document.addEventListener('input',event=>{const t=event.target,id=t.dataset.wbNote||t.dataset.wbDecision;if(!id)return;const editor=t.closest('[data-wb-editor]');state.drafts.set(id,{decision:editor.querySelector('[data-wb-decision]').value,note:editor.querySelector('[data-wb-note]').value});});
  $('wb-revision-files').addEventListener('change',event=>void upload(event.target.files));
  window.addEventListener('focus',()=>{if(!state.busy)void refresh(true).catch(error=>{state.error=error.message;render();});});
  window.WorkbenchStudio={getState:()=>JSON.parse(JSON.stringify({ready:state.ready,busy:state.busy,run:state.run,selected:[...state.selected],filter:state.filter,error:state.error,report:state.report}))};
  void connect();
})();
