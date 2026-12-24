"use strict";

// Resolve help when requested. Long imports and live charts replace controls
// frequently, so avoid per-row listeners and rescanning the page on each update.
const fieldHelp = (() => {
  const device = "CPU works for both training and prediction. Automatic uses verified CUDA where available. Reading files and extracting features still use the CPU.";
  const model = "Motion needs three acceleration and three magnetic axes. Relative posture needs acceleration alone. Six classes combine Running and Trotting. Seven keep them separate.";
  const labels = "Match animal IDs and logger times exactly. Use one behaviour per interval. Mark only what you observed and leave gaps elsewhere.";
  const interval = "The start is included and the end is excluded. Use the logger clock. Adjacent selections can share a boundary without counting the same sample twice.";
  const holdouts = "Keep all deployments of each animal together. Studio trains on the other animals, predicts the omitted animal and repeats for every animal. The final fit uses all eligible animals.";
  const recording = "Use the three original acceleration axes in g. Include timestamps or specify the source rate. Check the column mapping, animal IDs and units before running a long deployment.";
  const confidence = "The highest class probability is a model score. A value of 0.8 does not guarantee 80% accuracy on your animals. Compare against field observations.";
  const matrix = "Rows are observed behaviours and columns are predicted behaviours. The diagonal counts correct seconds. Read across a row to see which classes the model confuses.";
  const metrics = "Precision asks how often predictions of a behaviour were correct. Recall asks how much of that observed behaviour was found. F1 is their harmonic mean.";
  const reference = "Compare only seconds with a consistent, recognised observation. Review gaps, mixed labels and coverage alongside the score. Use new animals to assess transfer.";
  const evaluate = "Inspect scores from held-out animals or fresh, labelled recordings. Testing on training animals can overstate performance.";
  const benchmark = "Run the example locally to measure preparation, prediction and fitting speed. A result of 10× real time means one hour of recording takes about six minutes for that stage.";
  const mapping = "Check the detected axes, units, timing and ignored fields. If a mapping is wrong, fix the headers or units in a copy of the source file and import it again.";
  const batch = "Process one file at a time with the same settings. Each file gets its own run. A failed file does not block the others. Keep the launcher running.";
  const exportRun = "Save the predictions or model together with the run settings, input checksums and feature definitions. Use these files to document your analysis.";
  const topics = {
    citation: "Cite the associated study and report your Deer Studio version, model, sensor units, sampling rate and validation design. The same scientific-use terms cover the software, models and bundled datasets, even if you analyze the data in another tool.",
    pretrained: "Start with the built-in example or use a short recording of your own. " + model,
    training: "Learn the behaviours in your labels. An ordinary CPU can fit a small dataset. Try synthetic data to check the workflow before preparing field observations.",
    labelled: recording + " Training also requires behaviour labels, either in the sensor file or in a separate table.",
    fit: "Start with the default settings. For a quick check, reduce boosting rounds. Enable animal holdouts to test transfer before interpreting scores.",
    fitResult: "Your final model is saved locally. Apply it to other animals or inspect the animal holdouts first. A fit without holdouts needs a separate test set.",
    recording: recording,
    infer: "Choose a model compatible with every recording. Use the gear to change confidence or device. Run together pools selected files in one analysis. Review batch keeps files separate.",
    time: "Check gaps in the calendar, compare activity across days or zoom into a curve. Select an interval to restrict the next run. " + interval,
    activity: "Drag across the trace to zoom. Double-click to reset. Use the time slider to move without changing scale. Zooming leaves saved predictions unchanged.",
    budget: "This chart counts predicted seconds per behaviour. Check the time covered and the uncertain share before comparing animals. Unrecorded periods contribute no time.",
    bouts: "A bout is a continuous run of the same behaviour. Select a start time to inspect it. Rapid label changes can inflate bout counts.",
    reference, evaluate, matrix, benchmark, batch,
    curves: "Each point balances precision and recall at a different threshold. A high curve usually beats a low curve for the same behaviour. Check how common each behaviour was in the test data.",
    importance: "Local gain measures how much a predictor improved tree splits. Study permutation scores measure the loss after shuffling a predictor on held-out animals. Correlated features can share importance.",
    scores: metrics + " Average precision summarises the precision–recall curve across thresholds.",
    animals: "Each row describes an animal that was excluded from fitting. Look for poor transfer to individual animals even if the average looks strong.",
    study: "The study tested 20 model and class combinations on seven animals. Choose a model or animal to inspect its held-out results without retraining.",
    compare: "Mean gives each deer the same weight. Pooled scores combine all held-out seconds, giving longer labelled records more influence. Compare the same class set and metric.",
    series: "Select a recording to see its observed and predicted timeline. Gaps interrupt bouts. Short, fragmented predictions can match a time budget while missing the timing.",
    sample: "This recording was included in the packaged fit. Use Paper Example for its held-out predictions. Applying the packaged model to it tests the workflow only.",
    sampling: "Timing affects features. Studio keeps measured times at 9–11 Hz and resamples other rates to 10 Hz. Upsampling cannot recover missing movement.",
    predictors: "The target is one labelled second. Surrounding sensor samples supply movement context, including later samples. Allow for that context when selecting short excerpts.",
    validation: "The study reserved one deer for testing and tuned the model using only the remaining animals. The packaged fit then used all deer. A local fit uses the settings you choose.",
    hyperparameters: "These values describe the packaged fit. Use them to document the selected model. The settings you change in Training apply only to your own models.",
    sensors: "Read one behaviour column at a time. Each share is the fraction of the total mean absolute TreeSHAP contribution to that class score. The model was fitted on all seven deer. Correlations and group sizes affect the shares. Use animal holdouts to assess performance on new deer.",
    exports: exportRun,
    studyExports: "Use animal scores for between-deer variation, class scores for rare behaviours and the study provenance for the run settings and input identity.",
    resources: device,
    install: "Use a writable folder and keep the launcher open. After setup, a browser connects to the local server. Use diagnostics to check which installation you opened.",
    history: "Reopen a job to restore its inputs and settings. If the inputs have been removed, the saved result files are still available.",
    saved: "Saved imports are local copies. Selecting an import restores the original group. Open the saved run instead if you need later changes to IDs and ranges.",
    console: "Check the latest preparation stage, model device and errors. A run log can include local paths or recording names. Check its contents before sharing.",
  };
  const dialogs = {
    "Import recordings": recording,
    "Import report": mapping,
    "Inference settings": confidence,
    "Test a local model": evaluate,
    "Recordings & animal IDs": "Use one ID per biological individual across files and parts. Split a file at the change of animal and edit the original row boundaries.",
    "Add field observations": labels,
    "Original study recordings": "Choose whole animals. Preparing them loads the original sensors and study labels into the selected workspace. Existing saved analyses remain available.",
    "Batch inference": batch,
    "Cancel remaining files?": "The current file can finish. To continue later, keep the batch and choose Pause after file instead.",
    "Archived results": topics.history,
    "Export results": exportRun,
  };
  const links = {
    "#models": "Choose a ready-to-use classifier or train from your own observations.",
    "#inference": "Run a fixed study model on unlabelled data. Include observations if you want to compare its predictions.",
    "#method": "Inspect required sensors, behaviour classes, fitted settings and predictor definitions.",
    "#paper": topics.study,
    "#training": topics.training,
    "#predict": "Apply a saved local fit to new data with the same sensors. Train a local model first.",
    "#evaluation": evaluate,
    "#history": topics.history,
    "#setup": "Check CPU, memory and CUDA availability. Run the benchmark to estimate processing time on this machine.",
    "#step-content": "Move keyboard focus past the navigation to the current workspace.",
    "/diagnostics": "Inspect the local server and installation if the application fails to start.",
  };
  const train = {
    use_mag: "Enable only if all training and future recordings have three calibrated magnetic axes. Leave off for acceleration-only collars.",
    loao: holdouts + " Use at least two animals, with at least two behaviours in each training fold.",
    rounds: "Number of boosting steps. More steps cost time and may overfit. Start with 80 and check animal holdouts before increasing.",
    depth: "Maximum tree depth. Deeper trees can model more interactions but use more memory and can memorise individual animals.",
    learning_rate: "How much each new tree changes the model. Smaller values often require more boosting rounds. Start with 0.1.",
    device,
  };
  const ranges = {
    animal: "Assign a stable biological ID to this range. Leave blank to keep recorded IDs. Reusing one animal under different names can inflate validation scores.",
    first: "First original data row to include, starting at 1 after the header. When splitting at a change in animal, check the actual boundary.",
    last: "Last original row to include. Start the next adjacent range one row later to avoid duplicating samples.",
  };
  const ids = {
    console: topics.console,
    "field-guide": "Open a reference for the controls on this page. Hover or focus any control for a short tip, or tap a circled i for section help.",
    model: model,
    "study-model": model,
    mode: "Train from scratch to use new classes or sensor combinations. Continuing adds trees to a copy of a saved local fit and requires matching sensors and all original classes.",
    device,
    threshold: "Scores below this value become Uncertain. Zero keeps every prediction. The export retains the original class and probabilities.",
    "inference-run": "Restore a completed inference job and its saved inputs, model, time range and confidence threshold.",
    "vedba-source": "Vectorial dynamic body acceleration summarises movement across three axes. Recalculate to match training. Use DDMT values only if available for every input and validated for your study.",
    "pick-files": "Choose sensor files. Start with a short, representative recording and inspect the column mapping before running a whole folder.",
    "pick-folder": "Include supported recordings in subfolders. Separate deployments by animal if you plan to derive missing IDs from folder names.",
    "folder-ids": "Use the immediate parent folder for missing animal IDs. Check that folders represent individual animals, rather than dates or devices.",
    paperCodes: "Use only when Marked event follows the supplied study codebook. For your own behaviours, provide a label column or a separate observation table.",
    rate: "Samples per second from the logger. Leave blank for reliable timestamps. Without timestamps Studio constructs a relative clock and cannot identify gaps.",
    from: ranges.first,
    to: ranges.last,
    thumb: "Confirm only for the supported Thumb SPA layout. Compare dates, scale and axis signs against a calibrated DDMT text export first.",
    "label-file": labels,
    "label-template": "Save a CSV showing the expected columns and a sample interval for this animal. Replace the example with your own observations.",
    attach: "Use this file instead of embedded labels for the next run. Only complete, consistently labelled seconds are eligible.",
    "all-study": "Select or clear all study animals. Limit the selection for a faster first test.",
    "study-training": "Load selected study recordings with their labels into Training. Use the same IDs across all recordings of each deer.",
    "study-inference": "Replace the current pre-trained input with selected study recordings. Use Paper Example to assess performance on held-out deer.",
    "importance-group": "Sensor & family counts VeDBA with acceleration. Sensors shows it separately. Choose Feature families for related measurements, Feature blocks for extraction stages or Time scales for the windows used in each stage.",
    "importance-style": "Use stacked bars for an overview or a heatmap to compare small contributions. In Sensor & family, Heatmap by window splits each family into durations and contrasts. Each predictor counts once.",
    "importance-class": "Select the behaviour to inspect on this screen. Figure and CSV downloads still include all classes.",
    "paper-task": "Six classes pool Running and Trotting. Seven classes test these gaits separately. Scores reflect different tasks.",
    "paper-metric": "Accuracy weights seconds equally. Macro F1 weights behaviours equally, so errors on rare classes matter more.",
    "paper-algorithm": "Filter the table to XGBoost or Random Forest. Sorting and filtering leave the fitted models unchanged.",
    "paper-model": "Select the candidate used in the per-recording comparison and timeline.",
    "paper-session": "Switch the timeline to a different recording and compare observed and predicted durations.",
    "benchmark-hours": "Enter the total duration across recordings in hours. The CPU inference estimate scales linearly and excludes file import and training.",
    "stop-benchmark": "Request a stop to the speed test. No trained model or prediction job is saved.",
    "download-benchmark": "Save stage timings, workload and device details to compare machines or document performance.",
    "queue-all": "Select files overlapping the chosen time interval. Files outside the interval remain excluded.",
    "queue-dates": "Return to the calendar to change which recordings and intervals are eligible.",
    "queue-start": batch,
    "queue-cancel": dialogs["Cancel remaining files?"],
    "queue-history": "Reopen progress and exports for a saved batch without scheduling it again.",
    "slice-cancel": "Stop scanning or clear the time filter. Return to whole-file or row-based import.",
    "slice-stream": "Skip the time filter and import the full selection. Large text recordings can be read in blocks during inference.",
    "slice-previous": "Move to the preceding month containing recorded samples.",
    "slice-next": "Move to the next month containing recorded samples.",
    "slice-month": "Jump to a recorded month before selecting your dates.",
    "slice-extend": "Select another day to extend the current selection across several days.",
    "slice-position": "Move the selected interval along the recording while keeping its duration.",
    "slice-start": interval,
    "slice-stop": interval,
    "slice-import": "Import matching rows only. Review excluded files and clock gaps before comparing time budgets.",
    "nav-layer": "Switch between original input signals and saved predictions for this run.",
    "nav-session": "Focus the overview on one recording. With all sessions selected, simultaneous recordings contribute separately.",
    "nav-metric": "Choose what the colours or curve represent. Read the legend before comparing intervals. Blank bins have no contributing data.",
    "nav-month": "Choose a month with recorded data. The displayed month and the interval for inference can differ.",
    "nav-date": "Move the view to a logger date, then check the selected start and end before running.",
    "range-start": interval,
    "range-stop": interval,
    session: "Inspect this recording in the activity plot. The full-run downloads include every session.",
    follow: "Follow the newest predictions during a run. Turn off to inspect an earlier interval.",
    channel: "View a single acceleration axis or the derived movement signal, VeDBA. This changes only the plot.",
    "use-visible": "Copy the visible activity interval to the Time explorer for the next run.",
    "pan-left": "Move to an earlier part of the recording at the same zoom.",
    "pan-right": "Move to a later part of the recording at the same zoom.",
    pan: "Slide to an earlier or later time. Zoom in first if the whole recording is visible.",
    filter: "Limit the bout table to one behaviour. Predictions and time budgets stay unchanged.",
    "bout-limit": "Adjust the number of bouts per page. Smaller pages are faster for long recordings.",
    "back-page": "See the previous group of bouts matching this filter.",
    "next-page": "See the next group of bouts matching this filter.",
    "last-page": "See the final group of bouts matching this filter.",
    "compare-scope": "Score the whole run, one animal, one recording or just the interval visible in the activity plot.",
    "score-threshold": "Exclude low-confidence seconds from this comparison only. Higher scores may come at the cost of lower coverage. Saved predictions stay fixed.",
    "compare-reset": "Restore the comparison filters to their starting values.",
    "score-download": "Save the current comparison and its exclusions. Keep the score threshold and scope with the results.",
    "matrix-mode": matrix + " Row percentages show shares within each observed class.",
  };
  const actions = {
    upload: recording,
    synthetic: "Generate seven synthetic animals locally to practise training and evaluation. These scores have no biological interpretation.",
    "study-files": dialogs["Original study recordings"],
    ranges: dialogs["Recordings & animal IDs"],
    "clear-ranges": "Clear all selected ranges and external labels. Imported copies remain accessible in Run history.",
    "apply-ranges": "Use the edited ranges in this workspace. Changing them also resets the time selection.",
    "attach-labels": labels,
    "remove-labels": "Detach the observation table and return to the labels in the sensor files.",
    import: "Prepare the selected files locally. Unless you chose an interval, row limits apply to every file. Check the import report for skipped files.",
    "index-file": "Scan text timestamps in this browser before importing. Choose a short interval to test a large recording.",
    "cancel-import": "Stop after processing the current file. Review the files already imported in Run history.",
    report: mapping,
    "download-report": "Save a JSON record of accepted files, skipped inputs and import warnings.",
    sample: "Load the DT1 recording and six-class Motion model. This replaces your current study selection.",
    settings: "Choose a device and set the minimum confidence for the next inference run.",
    "apply-settings": "Keep these settings for the next prediction. Existing run files remain unchanged.",
    "prepare-time": "Index the example clock to try the calendar and interval selector.",
    "use-model": "Select this saved fit in custom inference. Import different animals for an independent test.",
    "test-local": "Load new recordings for this model and include labels to score them. This replaces the current selection.",
    "test-selected": "Replace training data and attached labels with observations from animals the model has never seen.",
    "local-eval": evaluate,
    "export-local": exportRun,
    export: exportRun,
    stop: "Request a stop for this job. Wait for the console status before starting another analysis.",
    probe: "Run the local speed test after current imports and jobs finish. The timings use example data and include a training stage. No model is saved.",
    "study-overview": "Return to the comparison grid and the recording timelines.",
    "paper-reset": "Restore the six-class Motion candidate and rank models by mean per-deer macro F1.",
    "retry-study": "Reload the saved timelines from the local server. If it fails again, check that you extracted the complete project.",
    "series-export": "Save the observed and held-out predicted intervals for this recording and model.",
    "sensor-focus": "Jump to the selected fit’s class contributions by sensor, feature family and time window.",
    "sensor-svg": "Save the selected chart with all classes in SVG format for editing or vector graphics.",
    "sensor-png": "Save the selected chart with all classes at four times its native dimensions.",
    "sensor-csv": "Download one row per behaviour and group in the selected view, with predictor counts, absolute contributions and percentage shares.",
    "predictor-csv": "Download each predictor’s contribution to every class, its physical sensor, family, extraction block and nominal window.",
    dismiss: "Close this panel and return to the workspace.",
  };
  const repeated = {
    "copy-id": "Copy the current animal ID to all parts of the same original file. Use only for a single animal.",
    split: "Divide the range in two, then adjust the boundary and animal IDs. The original recording stays intact.",
    remove: "Remove only this range from the current selection. Reopen the file later from Run history.",
    "paper-sort": "Sort this column. Select it again to reverse the order.",
    "paper-model": "Inspect this candidate across the recordings. The fixed study models remain unchanged.",
    "paper-view": "Compare observed bouts and predictions for this held-out recording.",
    eval: "Open the detailed evaluation with scores by behaviour and animal.",
    open: topics.history,
    collection: "Replace the selection with the whole saved import in its original order.",
    add: "Select this saved recording for analysis without copying it again.",
    delete: "Delete the local recording and prepared samples after confirmation. Saved job outputs remain, but the input will no longer reopen.",
  };
  const queue = {
    review: "Check which recordings overlap your selection. You can exclude individual files before starting.",
    current: "Return to the batch that is running or paused.",
    pause: "Finish the current file and wait. Resume from Run history when ready.",
    resume: "Continue the remaining files with the original batch settings.",
    cancel: dialogs["Cancel remaining files?"],
    retry: "Process failed files again without repeating successful ones. Check the log first.",
    open: "Open results for this recording only.",
  };
  const navigate = {
    calendar: "Choose a day with recorded data. Shift-click a second day to span multiple dates.",
    rows: "Line up days by time of day. Drag across a row to select a period.",
    curve: "Inspect the selected measure over time. Drag to select a span or use Ctrl + scroll to zoom.",
    back: "Move the displayed period earlier.",
    next: "Move the displayed period later.",
    in: "Zoom into a shorter time span.",
    out: "Show a wider time span.",
    full: "Display the full available time span.",
    csv: "Download the time bins shown in this overview. For individual seconds use the prediction export.",
    view: "Make the displayed time span the active interval.",
    all: "Clear the time restriction across selected recordings. Row selections still apply.",
    zoom: "Focus the curve on the selected dates without running a model.",
    preview: "Read up to the first 15 minutes of movement data in this interval before inference.",
    inspect: "Jump to the activity plot for the selected period in the first matching session.",
    model: "Keep the time interval and move to the model and device settings.",
    run: "Run the current model for the selected interval and save a new result.",
  };
  const downloads = {
    "CITATION.cff": "Save the software citation, DOI and separate manuscript reference with all author affiliations.",
    "LICENSE": "Read the terms for the software, models and bundled datasets. When sharing recordings, include this license and the metadata needed to interpret the data.",
    "paper_example.csv": "Save DT1 predictions from the model that excluded this animal from training.",
    "roc_auc_overall.csv": "Compare pooled and mean per-deer macro ROC AUC across 20 candidates.",
    "roc_auc_classes.csv": "One-versus-rest ROC AUC for each behaviour, pooled across held-out deer.",
    "roc_auc_animals.csv": "Inspect macro ROC AUC, scored seconds and the number of eligible behaviours for each deer.",
    "overall.csv": "Pooled and animal-level performance summaries across study candidates.",
    "animals.csv": "Scores broken down by held-out deer. Use this to inspect variation between animals.",
    "classes.csv": "Behaviour-specific support, precision, recall and F1.",
    "importance.csv": "Changes in held-out macro F1 when predictors are permuted.",
    "comparisons.csv": "Paired candidate comparisons, including adjustments for multiple tests.",
    "pr.csv": "Precision and recall across decision thresholds.",
    "sampling.csv": "Compare predictions at the original sampling times with those on a regular grid.",
    "timings.csv": "Study timings for the research hardware. Use Setup & hardware for a local estimate.",
    "evaluation.json": "Machine-readable study results and model details.",
    "provenance.json": "Study settings and input identity for reproducible reporting.",
    "sensor_shap.json": "All four fitted models’ contributions, predictor groupings and sampled seconds for reproducing the figures.",
    "paper_series.json": "Observed and predicted timelines across recordings and model candidates.",
    "paper_series.csv": "Time budgets and bout summaries for every study model and recording.",
    "archive.json": "File checksums for checking the study archive.",
    "recordings.json": "Inventory of recordings grouped by biological animal.",
    "source.json": "Import warnings, timing details and detected columns for this source.",
    "samples.csv.gz": "Prepared sensor data with calculated VeDBA, compressed as gzip.",
    "visible.csv": "Save only the seconds visible in the activity explorer.",
    "console.log": topics.console,
    "predictions.csv": "Every predicted second with confidence and class probabilities for the complete run.",
    "bouts.csv": "Contiguous predicted behaviours with start, end, duration and mean confidence.",
    "time_budgets.csv": "Time spent in each behaviour per animal across the complete run.",
    ddmt: "Download DDMT ethograms for completed files. Check the manifest for omissions.",
    csv: "Download tabular results for completed files. Check the manifest for omissions.",
    ethogram: "Save predicted intervals as DDMT bookmarks. Check the behaviour codes before importing.",
  };
  const summary = {
    "import-options": "Set a source rate for clockless files or restrict the original row range. Binary sensing layouts need extra checks.",
    "class-details": matrix + " " + metrics,
    "slice-preview": "Check the files and rows that will be included in the import.",
  };
  function describe(el) {
    const d = el.dataset;
    if (d.topic) return topics[d.topic] || dialogs[d.topic];
    if (el.id === "evaluate") return el.querySelector("optgroup") ? topics.study : topics.evaluate;
    if (el.id === "model" && el.querySelector("option")?.textContent.startsWith("Local")) {
      return "Choose a saved local fit. The short run ID links this model to its training settings and animal IDs in Run history.";
    }
    if (ids[el.id]) return ids[el.id];
    if (el.matches("[aria-disabled=true]")) return "Train a local model to unlock custom inference and evaluation.";
    if (d.train) return train[d.train];
    if (d.key) return ranges[d.key];
    if (d.queueAction) return queue[d.queueAction.split("-")[0]];
    if (d.navigate) return navigate[d.navigate] || "Choose this duration, then check the start and end before running.";
    if (d.studyAnimal != null) return "Include every study recording for this individual. Select at least two animals for holdouts.";
    if (d.zoom) return "Zoom the activity plot without changing the inference interval. Full restores the entire recording.";
    if (d.bout != null) return "Zoom to the start of this bout in the activity plot.";
    if (d.bin != null || d.day != null) return navigate.calendar;
    if (d.sliceDay != null) return "Select this recorded day. Use Extend selection to cover additional days.";
    if (d.minutes != null) return "Set the length of the import interval. All dates restores the full recording.";
    if (d.action === "run") {
      if (el.closest(".picker")) return "Predict complete seconds within the selected rows and dates. All selected files contribute to one result.";
      return "Save a new local fit with these settings. Choose labelled data above first. Animal holdouts require at least two individuals.";
    }
    if (d.action) {
      if (actions[d.action]) return actions[d.action];
      return repeated[Object.keys(repeated).find(key => d.action.startsWith(key + "-"))];
    }
    if (el.matches("summary")) {
      if (el.closest(".data-recipe")) return recording;
      if (summary[el.parentElement.id]) return summary[el.parentElement.id];
      if (el.closest(".mapping-audit,.assignment")) return mapping;
      if (el.closest("#queue-panel")) return "Inspect per-file status, errors and available downloads.";
      if (el.closest(".sensor-shap")) return topics.sensors;
      if (el.closest("#benchmark-panel")) return benchmark;
      if (el.closest(".exports")) return "Match these codes to the behaviour names before loading in DDMT.";
      if (el.closest(".attention")) return "Check why sections were excluded before reporting the time covered.";
      return topics.hyperparameters;
    }
    if (el.closest(".mapping-audit")) return mapping;
    if (el.closest(".queue-errors")) return "Limit the list to failed files to diagnose errors before retrying.";
    if (el.closest(".queue-files")) return "Include or exclude this recording from the batch. Dates apply to all selected files.";
    if (el.matches("a[download]")) {
      const file = el.pathname.split("/").pop();
      if (el.matches(".export-card")) return el.querySelector("small").textContent;
      if (el.pathname.includes("/models/")) return "Save the fitted settings, class order and predictor definitions for this model.";
      if (file.endsWith(".txt")) return "Save the original study recording for local inspection.";
      if (file.endsWith(".xlsx")) return "Check how numbered study events map to behaviours.";
      return downloads[file];
    }
    return links[el.getAttribute("href")];
  }

  const controls = "a,button,input,select,summary";
  const tip = document.createElement("div");
  tip.id = "field-tip";
  tip.setAttribute("role", "tooltip");
  const guide = document.getElementById("field-reference");
  let anchor, timer, leave;
  function hide() {
    clearTimeout(timer);
    clearTimeout(leave);
    if (anchor) {
      const ids = (anchor.getAttribute("aria-describedby") || "").split(" ").filter(id => id && id !== tip.id);
      if (ids.length) anchor.setAttribute("aria-describedby", ids.join(" "));
      else anchor.removeAttribute("aria-describedby");
      anchor = null;
    }
    tip.remove();
  }
  function show(el, delay) {
    clearTimeout(leave);
    if (!el || guide.open || anchor === el) return;
    hide();
    const message = describe(el);
    if (!message) return;
    timer = setTimeout(() => {
      if (!el.isConnected || !el.getClientRects().length || guide.open) return;
      anchor = el;
      tip.textContent = message;
      (el.closest("dialog") || document.body).append(tip);
      const rect = el.getBoundingClientRect();
      const x = rect.left + (rect.width - tip.offsetWidth) / 2;
      const y = rect.bottom + 9 + tip.offsetHeight <= innerHeight - 8 ? rect.bottom + 9 : rect.top - tip.offsetHeight - 9;
      tip.style.left = Math.max(8, Math.min(x, innerWidth - tip.offsetWidth - 8)) + "px";
      tip.style.top = Math.max(8, y) + "px";
      el.setAttribute("aria-describedby", ((el.getAttribute("aria-describedby") || "") + " " + tip.id).trim());
    }, delay);
  }
  document.addEventListener("pointerover", e => {
    if (e.pointerType !== "mouse" || e.buttons || e.target === tip) return;
    const el = e.target.closest(controls);
    if (el && !el.contains(e.relatedTarget)) show(el, el.dataset.topic ? 120 : 570);
  });
  document.addEventListener("pointerout", e => {
    const el = e.target.closest(controls);
    if (el && !el.contains(e.relatedTarget)) {
      clearTimeout(timer);
      leave = setTimeout(hide, 150);
    }
  });
  tip.onpointerenter = () => clearTimeout(leave);
  tip.onpointerleave = hide;
  document.addEventListener("focusin", e => {
    if (e.target.matches(controls) && e.target.matches(":focus-visible")) show(e.target, 120);
  });
  for (const type of ["focusout", "pointerdown", "input", "scroll", "close"])
    document.addEventListener(type, hide, true);
  window.addEventListener("resize", hide);
  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && anchor) {
      e.preventDefault();
      hide();
    }
  });
  new MutationObserver(() => {
    if (anchor && !anchor.isConnected) hide();
  }).observe(document.body, {childList: true, subtree: true});

  function nameOf(el) {
    if (el.dataset.bout != null) return "Bout start";
    if (el.dataset.bin != null || el.dataset.day != null || el.dataset.sliceDay != null) return "Recorded day";
    if (el.dataset.studyAnimal != null) return "Animal selection";
    if (el.closest(".queue-files")) return "Recording selection";
    if (el.dataset.action?.startsWith("paper-model-")) return "Model name";
    if (el.dataset.action?.startsWith("paper-view-")) return "Recording name";
    if (el.dataset.action?.startsWith("paper-sort-")) return "Column heading";
    if (el.dataset.navigate) {
      const names = {next: "Next period", back: "Previous period", in: "Zoom in", out: "Zoom out"};
      if (names[el.dataset.navigate]) return names[el.dataset.navigate];
    }
    const container = el.labels?.[0] || el;
    return el.getAttribute("aria-label") || Array.from(container.childNodes)
      .filter(n => n.nodeType === Node.TEXT_NODE).map(n => n.textContent).join("").trim() ||
      container.querySelector("b")?.textContent || el.textContent.trim();
  }
  function openGuide(trigger) {
    hide();
    const page = trigger.id === "field-guide";
    const scope = trigger.closest("dialog, section, #step-content") || document.getElementById("step-content");
    const title = page ? document.getElementById("heading") : trigger.parentElement;
    guide.querySelector("h2").textContent = title.textContent.trim();
    guide.querySelector("p").textContent = page ? ids["field-guide"] : describe(trigger);
    const list = guide.querySelector("dl");
    list.replaceChildren();
    const seen = new Set();
    for (const el of scope.querySelectorAll(controls)) {
      if (el === trigger || el.closest("#field-reference,[hidden],dialog:not([open])") ||
          (!page && el.dataset.topic) || el.id === "field-guide") continue;
      const message = describe(el);
      if (!message || seen.has(message)) continue;
      const name = el.dataset.topic ? el.parentElement.textContent : nameOf(el);
      if (!name) continue;
      seen.add(message);
      const term = document.createElement("dt"), definition = document.createElement("dd");
      term.textContent = name;
      definition.textContent = message;
      list.append(term, definition);
    }
    guide.showModal();
    guide.scrollTop = 0;
  }
  document.addEventListener("click", e => {
    const trigger = e.target.closest("[data-topic], #field-guide");
    if (trigger) openGuide(trigger);
  });
  // Topic names are fixed strings from the view templates, never file contents.
  return (topic, label) => '<button class="field-info" type="button" data-topic="' + esc(topic) +
    '" aria-label="Help with ' + esc(label || topic) + '" aria-haspopup="dialog"></button>';
})();
