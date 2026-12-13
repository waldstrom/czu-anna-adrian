# Audit of the additional reviewer documents

The new attachments contain **22 Reviewer 1 comments that were not in the original 32-item editor review**, plus **four author replies**. Many of those 22 comments overlap existing methodological concerns; they should not be described as 22 wholly new scientific problems. The commented document therefore contains **54 editor/reviewer comments and four author replies**, not 58 reviewer requests.

The most consequential new evidence is the actual supplement. **Table S2 is now available and confirms the unresolved 5-sample versus 20-point smoothing conflict. Table S4 reports one accuracy of 0.897, contradicting the manuscript’s “>90%” wording.** Neither author version supplies a completed new animal-level validation, a documented temporal holdout design, or new ablation results. The small tracked edits should be reviewed individually rather than treated as evidence that the main analysis concerns were resolved.

This report and [the structured review inventory](../validation_studio/additional_review_items.json) preserve the original 32 review IDs and add **AR01–AR22** for the newly visible Reviewer 1 comments. Shared paragraph proposals **AD01–AD22** prevent several comments on the same passage from generating competing replacements. All decisions begin pending. The source Word documents were read but not edited.

## Source identity and locators

Source abbreviations are used below. `C` followed by a number is the actual Word comment ID (`w:id`); the IDs are nonconsecutive in the document. `Pnnnn` is a reproducible audit ordinal over document-body paragraphs, including table cells. It is **not** an invented Word paragraph or page number. Every structured locator also records the native `w14:paraId` and the exact `word/document.xml` XPath. Table labels such as `T02R02C02` are audit labels accompanied by their exact XML paths.

Page references below identify the inspected packaged LibreOffice/PDF render. They are not assumed to match pagination in every Word installation. Comments, reply relationships and tracked changes were verified structurally in OOXML because PDF rendering does not reliably expose them.

| Code | Source file | Size | Comments | Tracked nodes | Tables |
|---|---|---:|---:|---|---:|
| RC | Manuscript with reviewer comments.docx | 6,696,520 bytes | 58 | 3 ins, 7 del | 1 |
| AP | Revision_Manuscript_XGBoost_model_AP.docx | 6,681,341 bytes | 0 | 3 ins, 1 del, 1 rPrChange | 1 |
| SUP | additional_file_1_XGB.docx | 26,364 bytes | 0 | none | 4 |
| PR1 | Manuscript_XGBoost_model_proofread(1).docx | 638,820 bytes | 0 | none | 1 |
| PR0 | Manuscript_XGBoost_model_proofread.docx | 638,820 bytes | 0 | none | 1 |

### Exact file checksums

These SHA-256 values identify the exact inspected files, including their comments and change markup.

- **RC** — `856709685f2ff5a22a135f7e68ffb7d6befbdc3bcc8a88f7e53850e476f79e9c`
- **AP** — `144becd0ec6ed7a0b7ca5770191bea31b2c1c0a168e55830e6b7e026f37f4db5`
- **SUP** — `45aef8b224e7544cf12ec05df80c4b028d1d244d98e203a8d2b3f8f30560c645`
- **PR1** — `748725f9898543fe6c5be23f437489081dfc51c8e258947b882ad2509043f31e`
- **PR0** — `748725f9898543fe6c5be23f437489081dfc51c8e258947b882ad2509043f31e`

**PR1 and PR0 are byte-for-byte identical**, confirmed by direct byte comparison as well as the matching 638,820-byte size and SHA-256. The newly uploaded proofread copy therefore contributes no new textual revision or comment.

RC and AP have the same reconstructed pre-change paragraph-text hash shown below, but different tracked-edit branches. Their accepted-text views are not identical:

`9f3135a07019e8701dd91bda1ea168052a6f9be6d5c0ab3849630aca11ce5b70`

The RC comments part contains 32 entries attributed to **Editor (LT)**, 22 to **Reviewer 1**, and four to **Pilská Anna**. All 58 extended-comment records are marked open (`done=0`). AP has no comments part; that absence does not prove that comments were resolved or accepted.

## Findings that change the earlier audit

### 1. S2 is available, and its smoothing statement remains inconsistent

Supplement S2, `SUP:T02R02C02`, native paragraph `0489636B`, says:

> The acceleration measured in each orthogonal axis, smoothed over 20 data points (1 sec).

Both RC and AP Methods, `P0037`, native paragraph `00000029`, still specify a **five-sample Savitzky–Golay filter, polynomial order 2, at 10 Hz**, labelled 0.5 s. There is no tracked correction to that paragraph in either author document. The statement is visible on AP rendered page 8 and the supplement row on rendered page 1.

Using the manuscript’s nominal sample-support convention, `N/f`, five samples at 10 Hz correspond to 0.5 s and 20 samples to **2 s**. The first-to-last timestamp span of N regularly spaced observations is `(N−1)/f`, so the support convention should be explicit; neither convention makes 20 observations equal 1 s at 10 Hz. The discrepancy could involve a different native rate, an earlier export, a distinct static-component filter, or a drafting error. The supplied files do not identify which explanation is correct.

**Required action:** replace the earlier “S2 unavailable” status with **“S2 inspected; stage/rate/filter contradiction unresolved.”** Do not silently substitute five for 20. Recover the actual source settings and distinguish signal smoothing from the static/gravity estimator. Proposed edits AD03 and AD20 preserve that requirement.

### 2. The VeDBA definition is incomplete, and the ablation request is explicit

S2 `T02R03C02`, native paragraph `7BA53349`, describes VeDBA as the square root of the sum of squared acceleration axes, without stating whether those axes are dynamic or how static/gravity acceleration was removed. That wording is visible on supplement page 1. Reviewer 1 **C24** explicitly asks how VeDBA was calculated and why it is separate from acceleration; **C29** asks how the S2 streams connect to S3 statistics and the plotted importance groups.

Reviewer 1 **C41**, anchored to the Figure 3 caption (`RC:P0064`, native `00000043`), explicitly asks to refit a model using **only acceleration** to judge the benefit of magnetometer inputs. Feature importance cannot answer that refitting question. The current prospective extension to acceleration / acceleration+magnetometer / acceleration+VeDBA / acceleration+both is a useful way to separate feature-family effects, but the attachment does not itself contain a verbatim four-arm ablation request or completed ablation results.

**Required action:** state `dynamic axis = measured axis − specified static estimate`, then define the vector magnitude of those dynamic axes. Record the estimator, support, units, processing order and boundaries. Treat this as the documented revised derivation unless historical DDMT/export settings establish equivalence. Use AD04, AD05 and AD09.

### 3. The documents still avoid LOOCV and do not document a coherent validation sequence

RC and AP `P0225`, native `000000F7`, retain:

> We employed a 25-fold repeated stratified random-split cross-validation

and:

> LOOCV was explicitly avoided because the data originated from two separate enclosures with differing observational methods

The full paragraph is unchanged by tracked edits and was visually checked on AP render page 19. Methods `P0037` instead describes an 80:20 stratified split, and `P0041` calls the validation repeated random splitting “on the test dataset.” Reviewer 1 **C64** asks whether these are separate validation stages. Editor **C28** already asked for leave-one-individual-out evaluation or substantial contiguous test chunks.

The prediction target must determine the heldout unit. Leaving one sensor observation out is different from leaving one animal out. For performance on new individuals, the revised primary design should be described as **leave-one-animal-out over seven verified animal IDs**, with grouped inner tuning inside the six training animals, actual per-animal/class results, and explicit uncertainty limits. Enclosure heterogeneity is a reason to inspect transfer limitations; it is not a justification for placing neighbouring observations from the same animal/bout in training and testing.

The manuscript reports one female at Hutě pod Třemšínem in 2019 and six at Podlesek in 2024 (`RC:P0025–P0026`, native `0000001E` and `4F9641AE`). Animal, site, year/cohort and observational conditions are confounded, particularly for the sole animal at the first site. Six distinct Podlesek animals versus recollaring still requires records, as Editor C16 noted. A leave-one-animal-out result cannot independently isolate new-site transfer with that allocation. AD06 and AD17 make these limits explicit.

### 4. Fifteen-second grouping is the current prospective choice, not a recovered manuscript method

No **15-s / 15-second / fifteen-second temporal grouping rule** was found in the extracted body text, comment text or four supplement tables. The reviewer requests meaningful temporal holdouts and an explanation of model fitting, not a particular 15-s duration.

If the current user-selected analysis uses 15-s intervals, label them as **prospective fixed temporal groups**. They are separate from feature-window length, prediction stride, annotation label runs and biological bouts. The boundary gap is another separate setting: the current initial default is 3 s and is configurable, with adequacy checked against the actual filtering and feature support. Neither 15-s groups nor a 3-s gap prove biological independence. The temporal analysis concerns held-out periods of represented animals, whereas the primary animal-level design concerns unseen animals. AD13 provides suitable prospective wording.

### 5. S4 supplies historical values, not proof of temporal stability

The complete table was visually checked on supplement render page 2:

| S4 row | Calendar start | Calendar end | Reported accuracy |
|---|---|---|---:|
| T04R02 | 28 February 2019, 14:59 | 1 March 2019, 10:57 | 0.907 |
| T04R03 | 14 March 2019, 14:35 | 14 March 2019, 15:53 | 0.921 |
| T04R04 | 12 August 2024, 19:19 | 14 August 2024, 23:24 | 0.924 |
| T04R05 | 15 August 2024, 16:39 | 22 August 2024, 14:17 | 0.929 |
| T04R06 | 22 August 2024, 16:29 | 23 August 2024, 14:46 | 0.897 |

The table spans **89.7–92.9%**. The last entry contradicts RC/AP `P0218` (native `000000F0`), which says accuracy remained **“>90%”**; that Results passage was visually checked on AP page 16. These endpoints are calendar spans, not measured continuous labelled observation durations. They cannot be summed as an annotation-hour denominator.

The caption calls the five windows independent and infers stability, but the table does not give animal identities, class support, evaluated counts/durations, model identity or training exclusions. Reviewer 1 C56 asks whether a fixed model was applied to separate windows or each window was held out during a new fit; C57 asks what folds and cross-fold tests mean. Neither is answered by the table. The reported **McNemar p>0.05** does not establish equivalence or stability; its paired observations and discordance counts are not supplied.

**Required action:** retain these numbers only as identified historical descriptive summaries until their provenance is established, correct the >90% statement, and report the new temporal design/results separately. Use AD13, AD14 and AD22. Do not copy these old scores into the new validation plots as if they were a new run.

### 6. S1 and S3 resolve some factual gaps but leave important scope questions

S1 `T01R10C01` explicitly labels **“7. Other (excluded)”**, with rare behaviours/self-care/shaking/cleaning others as its description. This supplies actual documentary evidence of an exclusion label. It does not by itself prove whether exclusion occurred during training, evaluation, or duration accounting, and it does not establish whether 30.4 h includes Other. The revised Other policy must be documented separately from the historical one (AD21).

S3 lists seven summary statistics and describes **sliding** windows of 0.1–3 s, while Methods says **nonoverlapping** 1-s windows after 1-Hz aggregation. A sliding window can have stride equal to its width, so the word alone does not prove overlapping historical features; it reinforces the need to specify both width and stride. The candidate 49-feature structure is consistent with seven streams (three acceleration axes, three magnetometer axes, one VeDBA stream) multiplied by seven statistics, but the actual exported feature list and low-sample rules must be verified (AD03/AD05).

### 7. The supplement’s references are now identifiable but still incomplete

S2 cites Wilson, Shepard and Liebsch (2008); Bidder, Qasem and Wilson (2012); Qasem et al. (2012); Williams et al. (2017); and Chakravarty et al. (2019). The supplied AP bibliography includes Chakravarty et al. (2019), numbered 14 (`AP:P0270`, native `55B833C9`). No matching full entries were found for the other four cited author/year works, and the two-page supplement has no reference list.

Verify those exact works and add complete entries with a consistent citation style. This audit does not guess titles or DOIs. The main body also retains mixed author-year and numbered citations, so a numbered reference list alone does not complete the consistency correction.

## All 22 additional Reviewer 1 comments

The original comment wording, exact selected anchor and full before/after proposals are retained in the structured inventory. The table below gives an easy action summary. R IDs point to related existing editor concerns; a dash denotes an editorial request without a direct original item.

| Added ID / Word comment | Easy summary and action | Related original items | Shared drafts |
|---|---|---|---|
| **AR01 / C3** | **Add “behaviour classification” as a keyword.** The AP file already proposes this keyword, but the commented file does not include it. | — | AD01 |
| **AR02 / C5** | **Remove programming language as a scientific distinction.** Report Python and versions in Methods; the language is not a reason to expect better classification. | R29 | AD02 |
| **AR03 / C21** | **Explain the processing order and window-duration experiment.** Show how raw sampling, filtering, feature windows and emitted predictions relate. | R04, R05, R06, R07, R28 | AD03, AD05 |
| **AR04 / C22** | **Clarify what “aggregated to 1 Hz” means.** A feature vector every second is different from retaining one raw sensor sample per second; the author’s “yes” needs a full methods description. | R05, R07, R28 | AD03 |
| **AR05 / C24** | **Explain VeDBA and why it is a separate feature family.** VeDBA is derived from acceleration. State the gravity/static subtraction and do not describe it as another sensor. | R05, R16, R19 | AD04, AD05 |
| **AR06 / C29** | **Connect S2 variables, S3 statistics and Figure 3 families.** Explain the streams → window statistics → actual columns → grouped importance relationship. | R05, R19, R23, R28 | AD03, AD04, AD05, AD08 |
| **AR07 / C32** | **Separate the validation design from metric definitions.** The two Methods sections overlap and leave the actual testing scheme unclear. Renaming a heading alone is insufficient. | R02, R03, R22 | AD06, AD07 |
| **AR08 / C34** | **Report the role and values of MCC.** MCC is mentioned and a difference appears later, but full absolute scores and a consistent metric set are needed. | R22 | AD07, AD12 |
| **AR09 / C39** | **Define how feature contribution was calculated.** Add the exact method before interpreting the plotted feature-family contributions. | R23 | AD08 |
| **AR10 / C41** | **Refit an acceleration-only model to test magnetometer value.** Feature importance does not show how a model would perform without magnetometer inputs. | R16 | AD09 |
| **AR11 / C44** | **Explain features from a 0.1-s window at 10 Hz.** There is only one retained observation per axis at that support; higher moments cannot be treated as informative estimates. | R05 | AD03, AD05 |
| **AR12 / C48** | **Identify which configuration produced AUC 0.99.** Tie each reported AUC to the exact input rate, feature duration, stride and run. | R22 | AD10 |
| **AR13 / C49** | **State whether “1 Hz model” means the “1 s pipeline”.** Do not interchange sensor frequency, feature duration and prediction output rate. | R07, R28 | AD03, AD10 |
| **AR14 / C51** | **Clarify confusion normalization and provide precision and tables.** Name the configuration, explain count colours and row-normalized recall, and provide exact tables including precision. | R10, R13, R22 | AD11, AD07 |
| **AR15 / C52** | **Explain the RF comparison and what mean accuracy averages.** State matched splits, tuning effort and whether a mean is over windows, animals or repeated runs. | R08, R09, R22 | AD12, AD06 |
| **AR16 / C56** | **Describe how temporal models were trained and tested.** The calendar intervals in S4 do not say whether one fixed model or separately refitted holdout models were used. | R02, R04, R09, R22 | AD13, AD14, AD22 |
| **AR17 / C57** | **Define the temporal folds and the test across them.** Identify the paired observations and test; non-significance is not evidence of temporal stability. | R09, R22 | AD13, AD14, AD22 |
| **AR18 / C60** | **Reconcile 1-Hz sampling with 0.1-s feature windows.** At a genuinely retained 1-Hz rate, a 0.1-s feature window cannot supply the advertised sample support. | R05, R07 | AD03, AD05 |
| **AR19 / C62** | **Do not blame running errors on duration alone.** Separate scarcity of independent examples, transition mixing, signal support and duration; the summaries do not isolate causation. | R06, R10, R13, R18 | AD15, AD13 |
| **AR20 / C63** | **Show training sample counts per behaviour beside runtime.** Hardware requirements cannot be assessed without actual rows/windows, feature counts and measured computation. | R13, R25 | AD16 |
| **AR21 / C64** | **Reconcile a single 80:20 split with 25 repeated splits.** Methods and Discussion must describe one coherent design; use precise grouped outer/inner terminology in the revised run. | R02, R03, R08 | AD06, AD17, AD12 |
| **AR22 / C68** | **Verify that reviewers can access the repository.** Check the released code/data from a non-author session and provide a real versioned archive. | R01 | AD18 |

The genuinely newly explicit requests include the keyword, removing language as an Introduction distinction, the VeDBA/feature hierarchy, a refitted acceleration-only comparison, a coherent temporal-model design, mixed-behaviour windows, and configuration-specific score/caption identification. Other comments independently reinforce the original sampling, tuning, support, runtime, uncertainty and access concerns. Every one of the 22 comment records is retained rather than silently deduplicated away.

## The four author replies are evidence of author intent, not completed analyses

The reply relationships below are verified in `commentsExtended.xml`; they are not inferred only from proximity.

| Author reply / parent | Exact reply | Interpretation and remaining evidence |
|---|---|---|
| **C9 → C8** | Together RF are effective  | The broader RF/XGBoost sentence is tracked in RC; AP retains the original superiority wording. The claim still needs qualification. |
| **C23 → C22** | yes | “Yes” appears to endorse one feature vector per second, but does not identify all historical smoothing, sample-rate and feature-support stages. |
| **C31 → C30** | Train and test were kept out from optuna run | The historical tuning/tune.py objective fits X_train, predicts X_test and returns accuracy_score(y_test, preds) in each Optuna trial. Ask for the exact historical script/commit, data separation and logs; do not accept the reply as proof that test data were excluded. |
| **C36 → C35** | True, i‘ll fix it | Both RC and AP have a tracked +TN insertion, but the inspected AP render still shows TP alone. Verify accepted Word mathematics and the final rendering. |

The Optuna reply is particularly consequential. The historical [tuning objective](../tuning/tune.py) retained in the repository explicitly performs `model.fit(X_train, y_train)`, then `model.predict(X_test)`, and returns `accuracy_score(y_test, preds)` for each Optuna trial. That observed code path is inconsistent with treating the reply “Train and test were kept out from optuna run” as proof of a test-independent historical search. It remains possible that the author refers to a different script, data partition or run; the exact commit, configuration, data lineage and logs are needed to settle that. The new nested implementation does not retroactively establish what happened in the historical run.

## All tracked edits and what they actually change

There are **10 tracked OOXML nodes in RC** (three insertions, seven deletions) and **five in AP** (three insertions, one deletion, one formatting change). Several nodes jointly implement one wording change; they are not 15 independent substantive revisions. All are attributed in the files to Pilská Anna.

| Intended edit | RC markup | AP markup | Audit conclusion |
|---|---|---|---|
| Add “behaviour classification” keyword | Not present in accepted-text view | P0016: insertions 0 and 2; run-format change 1 | Useful editorial proposal, already present only in AP. |
| Remove “implemented in Python” from the Introduction argument | P0020: deletion 6 | P0020: deletion 3 | Present in both author branches; software versions should remain in Methods. |
| Broaden the imbalance claim to RF and XGBoost and soften comparative words | P0020: insertions 7/13 and deletions 10–15 | Not present; original XGBoost superiority wording remains | A partial wording change, not evidence that either algorithm solves scarce independent class support. |
| Shorten the validation heading | P0040: deletion 33 | Heading remains “validation and evaluation metrics” | Does not resolve the duplicated Methods content or testing ambiguity. |
| Add TN to the accuracy numerator | P0054: insertion 37 | P0054: insertion 4 | OOXML records the intended correction, but the inspected AP PDF still displays TP alone. Accept/repair and visually verify the native Word equation before claiming the fix is complete. |

None of those tracked edits changes the five-sample filter paragraph, the 80:20 split description, the 25 repeated random-split justification, the LOOCV avoidance statement, the S4 independence claim, or the old performance values. AP’s absence of comments is not evidence that the 22 Reviewer 1 requests were addressed.

## Key before/after paragraph proposals

The following excerpts show the most consequential proposed replacements. The complete exact source paragraphs and all 22 shared edits are in the structured inventory for the interactive accept/reject page. **Prospective wording must not be changed to a completed-results claim before the required real-data analysis and author checks exist.**

### AD03. Separate sampling, smoothing, feature duration and output stride

**Before / source issue:** The data were subsequently aggregated to 1 Hz, after which features were computed on nonoverlapping 1-s windows.

**Suggested after:** The revised analysis will distinguish the acquisition sampling rate, any retained input rate, signal-filter support, feature-window duration and prediction stride. Signals will be processed separately within each animal, recording session and continuous segment, and within the appropriate training or test partition. For each prespecified configuration, statistics will be calculated from the retained sensor observations within a window of duration W seconds and emitted at stride S seconds; one feature vector per second does not imply that the original sensor was sampled at 1 Hz. A 0.1-s window at 10 Hz contains one retained observation, so statistics requiring additional observations will be omitted and the actual feature set recorded rather than treating undefined moments as estimated variability. [AUTHOR INPUT: confirm the original processing sequence, native sample rate at each stage, selected filter width/order, feature widths/strides and handling of previously smoothed inputs. Reconcile the separate 20-point statement in Table S2 before describing the historical pipeline.]

**Source anchors:** RC:P0037 (native 00000029); AP:P0037 (native 00000029).

**Required before finalizing:** Verify raw versus preprocessed provenance. Resolve 5-sample versus 20-point smoothing and stage/rate information. Complete identified-data analyses before changing this draft to past tense.

### AD04. Define VeDBA as derived dynamic acceleration

**Before / source issue:** A second measure of total body acceleration, which provides values closer to the true acceleration experienced. It is calculated as the square root of the sum of each acceleration axis squared. 

**Suggested after:** VeDBA is a derived summary of the accelerometer signal, not an additional physical sensor. In the revised pipeline, a specified estimate g_i(t) of the static/gravity component will be subtracted from each acceleration axis a_i(t), giving d_i(t) = a_i(t) − g_i(t); VeDBA(t) = sqrt[d_x(t)^2 + d_y(t)^2 + d_z(t)^2]. The static-component estimator, its temporal support, units, boundary handling and order relative to other filtering will be recorded for every configuration. VeDBA-derived summaries will be labelled as a separate feature family so their incremental contribution can be tested without implying an independent measurement. [AUTHOR INPUT: recover the historical DDMT/exported VeDBA definition and verify whether its axis inputs were already dynamic; do not assume that this newly documented derivation reproduces the historical column.]

**Source anchors:** SUP:P0037 (native 7BA53349); RC:P0037 (native 00000029).

**Required before finalizing:** Identify historical raw/static/dynamic axis inputs and calibration. Record the revised static-component support and boundary rule.

### AD09. Plan explicit magnetometer and VeDBA ablations

**Before / source issue:** Figure 3 reports normalized feature-family contributions, but no refitted acceleration-only comparison is described.

**Suggested after:** To assess the incremental value of magnetometry and derived VeDBA, the revised comparison will keep the base accelerometer axes and vary the inclusion of the other feature families: acceleration alone, acceleration plus magnetometer, acceleration plus VeDBA, and acceleration plus both. These configurations will use matched outer animal groups, the same prespecified temporal settings and comparable inner-search budgets. Each model will be refitted for its selected features. Results will include class-specific errors, animal-level performance, computation and retained coverage; comparisons on common annotated times will be reported separately from native-window estimates. [AUTHOR INPUT: confirm the prespecified ablation matrix and actual data availability before the run; report the completed effects rather than inferring them from Figure 3.]

**Source anchors:** RC:P0064 (native 00000043); SUP:P0033 (native 1F4DBE47); SUP:P0036 (native 680AA693); SUP:P0039 (native 578282C2).

**Required before finalizing:** Verify acceleration, magnetometer and VeDBA provenance. Prespecify the four configurations and tuning budget. Complete the matched comparisons.

### AD13. Prespecify temporal evaluation separately from feature duration

**Before / source issue:** The temporal stability analysis showed consistent accuracy (>90%) over extended periods… [No temporal training/holdout procedure is specified in this paragraph.]

**Suggested after:** A separate temporal sensitivity analysis will assess held-out periods within represented animals. Under the current prospective user-selected plan, contiguous 15-s intervals will define grouping units; these are not 15-s feature windows, verified biological bouts or proof of independence. All eligible feature windows assigned to a temporal group will remain together. The configurable boundary gap will be recorded separately (initial default 3 s), checked against the full filtering/feature support, and justified before examining test scores. Each outer model and its inner tuning will exclude its held-out periods and required boundary support. We will report interval assignments, animal/session coverage, class counts and the precise training/refitting scheme. This analysis answers a different question from leave-one-animal-out validation. [AUTHOR INPUT: confirm the temporal plan and gap; the supplied documents do not specify a 15-s grouping rule.]

**Source anchors:** RC:P0218 (native 000000F0); SUP:P0073 (native 478A95F6).

**Required before finalizing:** Prespecify temporal grouping, gap and target. Verify source timing and sufficient feature support. Run and retain exact training/test manifests.

### AD14. Qualify the historical temporal result and remove stability-by-nonsignificance

**Before / source issue:** The temporal stability analysis showed consistent accuracy (>90%) over extended periods… McNemar’s tests across folds showed no significant instability (p>0.05)…

**Suggested after:** The historical supplement reports accuracies of 0.907, 0.921, 0.924, 0.929 and 0.897 for five calendar intervals, a range of 89.7–92.9%; not every value exceeds 90%. These summaries will remain exploratory until the original training exclusions, evaluated observations, model identities and class/animal support are verified. A non-significant McNemar result does not demonstrate equivalence, temporal stability or independence. Revised temporal results will be reported with the actual holdout design, coverage and uncertainty in [AUTHOR INPUT: completed-run tables], separately from the primary new-animal evaluation. [AUTHOR INPUT: recover the original paired observations/test implementation if retaining any historical test, or remove the unsupported claim.]

**Source anchors:** RC:P0218 (native 000000F0); SUP:P0073 (native 478A95F6).

**Required before finalizing:** Recover original temporal split/model/test provenance. Replace with the completed prespecified temporal analysis where available.

### AD17. Replace the reason for avoiding LOOCV with a qualified animal-level design

**Before / source issue:** We employed a 25-fold repeated stratified random-split cross-validation… LOOCV was explicitly avoided because the data originated from two separate enclosures with differing observational methods…

**Suggested after:** For the primary question of performance on an unseen individual, the revised analysis will use leave-one-animal-out outer validation across seven verified animal IDs: each eligible animal will be tested after training on the other six, with all tuning and learned transformations restricted to grouped inner splits of those training animals. Results will be reported for each held-out animal and class as well as for pooled out-of-fold predictions. The manuscript reports one animal at Hutě pod Třemšínem in 2019 and six at Podlesek in 2024; this allocation confounds animal identity with site, year/cohort and observation conditions, especially for the sole animal at the first site. It cannot independently establish generalization to new sites. This limitation will be reported rather than used to justify putting neighbouring windows from the same animal/bout into both training and test sets. The separate 15-s temporal-group plan is prospective and will be labelled as a within-represented-animal sensitivity analysis. [AUTHOR INPUT: verify seven distinct IDs, the six-animal versus recollaring ambiguity and the final nested configuration before the rerun.]

**Source anchors:** RC:P0225 (native 000000F7); AP:P0225 (native 000000F7); RC:P0025 (native 0000001E); RC:P0026 (native 4F9641AE).

**Required before finalizing:** Verify all animal/deployment identities and cohort allocation. Do not equate lower apparent random-split variance with valid new-animal performance. Complete the grouped analysis.

### AD19. Accept and visually verify a correct multiclass accuracy equation

**Before / source issue:** The original mathematical numerator is TP; the author files contain a tracked +TN insertion that did not display in the inspected AP PDF.

**Suggested after:** Overall multiclass accuracy is Accuracy = (sum_i C_ii) / (sum_i sum_j C_ij), where C is the confusion matrix. For a binary classification, the equivalent expression is Accuracy = (TP + TN) / (TP + FP + TN + FN). [AUTHOR INPUT: insert the equation using native Word equation structure, accept the intended correction and inspect the final Word/PDF rendering.]

**Source anchors:** RC:P0054 (native 00000039); AP:P0054 (native 00000039).

**Required before finalizing:** Accept/verify the intended tracked change in the authoritative Word file. Inspect the final rendered numerator and multiclass definition.

### AD20. Reconcile the newly available Table S2 smoothing row

**Before / source issue:** The acceleration measured in each orthogonal axis, smoothed over 20 data points (1 sec).

**Suggested after:** Smoothed acceleration: each axis will be processed using the explicitly documented filter and native sampling rate for that stage. The revised table will state the filter type, sample count, polynomial order where applicable, physical support and boundary rule, and will describe any separate static/gravity estimator in its own row. [AUTHOR INPUT: the current S2 phrase “20 data points (1 sec)” is inconsistent with a 10-Hz stage, for which the nominal N/f support is 2 s; 5 samples at 10 Hz give 0.5 s. Verify whether 20 points referred to another native rate, an upstream export, a different smoothing stage or a drafting error. Do not automatically replace 20 with 5 until this provenance is resolved.]

**Source anchors:** SUP:P0033 (native 1F4DBE47); SUP:P0034 (native 0489636B); RC:P0037 (native 00000029); AP:P0037 (native 00000029).

**Required before finalizing:** Recover historical filter/export settings and native rates. Distinguish dynamic-signal smoothing from static-component estimation. Make main text, supplement, code and figure captions agree.


## Crosswalk: the 32 editor comments are preserved

The commented Word file’s editor comments map to the existing review as follows. No existing item should be discarded merely because a new Reviewer 1 comment overlaps it.

| Existing ID | Actual Word editor comment | Existing concern |
|---|---|---|
| R01 | C67 | Make code and data accessible |
| R02 | C28 | Test independent animals and recording blocks |
| R03 | C30 | Keep Optuna away from the outer test |
| R04 | C20 | Separate smoothing across train/test boundaries |
| R05 | C43 | Explain how one-sample windows produce features |
| R06 | C61 | Recheck the short-window advantage |
| R07 | C58 | Do not equate 1 Hz output with 1 Hz recording |
| R08 | C65 | Give RF comparable tuning |
| R09 | C54 | Replace the repeated-split significance argument |
| R10 | C53 | Show whether the improvement matters ecologically |
| R11 | C8 | Remove the generic imbalance advantage |
| R12 | C17 | Explain 185 h of video versus 30.4 h of labels |
| R13 | C50 | Show independent support for running and trotting |
| R14 | C1 | Put seven deer and 30.4 h in the abstract |
| R15 | C2 | Moderate transferability claims |
| R16 | C25 | Check whether magnetic heading acts as an enclosure cue |
| R17 | C26 | Say whether pitch and roll were used |
| R18 | C19 | Clarify what happened to Other |
| R19 | C27 | Reconcile 20-point versus five-point smoothing |
| R20 | C18 | Report annotators and time alignment |
| R21 | C35 | Fix accuracy |
| R22 | C46 | Provide all metrics and confidence intervals |
| R23 | C38 | Define importance calculation and normalisation |
| R24 | C40 | Make Figure 3 and the text agree |
| R25 | C45 | Substantiate timings and explain the 1 s choice |
| R26 | C55 | Correct “precision and recall >0.94” |
| R27 | C66 | Correct the duration range in the conclusion |
| R28 | C42 | Define feature duration before Results |
| R29 | C0 | State the specific research contribution |
| R30 | C4 | Classify HMMs more carefully |
| R31 | C59 | Unify references and repair missing citations |
| R32 | C16 | Clarify “recollared” |

## What can be accepted now, and what remains pending

The keyword and removal of the irrelevant language phrase are straightforward editorial decisions. The intended accuracy correction is conceptually correct but needs final native-equation/render verification. The separate introductory imbalance wording and heading edits are partial improvements that do not finish the underlying scientific revisions.

The identified-data grouped validation, independent tuning, temporal comparison, four-family ablations, actual class/animal support and measured runtimes require completed analysis artifacts. Historical preprocessing provenance, static/dynamic acceleration definitions, annotation/Other denominators, animal identities and original temporal fits require author records. Repository access and an archival DOI require real external verification and release evidence. None of those tasks is completed by accepting a paragraph or by passing a synthetic software test.

## Verification record

All four new DOCXs and the original proofread file were read as ZIP/OOXML sources. The audit extracted body paragraphs, table cells, comments and exact anchors, extended-comment parent/resolution metadata, text insertions/deletions and formatting-change nodes. The 22 additional comment IDs, 32 editor mappings, four threaded replies and 15 tracked nodes were checked for complete coverage. Before/after source locators are checked against native paragraph IDs and exact XML paths.

The supplement was rendered and both pages inspected in full. AP was rendered to 32 pages; relevant pages 8, 11, 16 and 19 were inspected for the filter statement, equation display, temporal/metric claims and validation discussion. Internal extracts and renders are in `analysis/documents-20261210/` in the working session. Those diagnostic artifacts are not asserted to be a versioned public archive, and the source Word documents were not rewritten.

This audit supplies source-backed findings and proposed text. It does not add new measurements, reinterpret a comment as an accomplished experiment, or resolve an author fact that the supplied files do not establish.

