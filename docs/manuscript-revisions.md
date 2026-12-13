# Manuscript revision drafts

These are **proposed before/after passages**, not edits already applied to a Word manuscript. The source is the supplied `Manuscript_XGBoost_model_proofread.docx`, identified by paragraph IDs from the review extraction. The IDs are review locators, not Word paragraph numbers or published line numbers. The source document is not redistributed here.

The local interface also links to **Manuscript decisions**, an interactive before/after review with all 32 reviewer comments and 36 proposed edits. It supports accept/reject, custom wording, saved decisions and export. Those decisions record editorial choices; accepting a passage does not run an analysis or resolve a placeholder. This document adds the repository source audit and updated implementation context.

**Historical scores below are quoted only as historical results.** No replacement scientific results, annotation agreement, archive DOI or independent validation outcome has been invented. Text marked `[AUTHOR INPUT]` requires factual records; text marked `[RUN RESULT]` requires a completed and inspected study analysis. The examples of past-tense Methods wording become usable only after the stated work has actually been performed.

## 1. Abstract: disclose the sample

**Source:** P012/P036. Reviewer M14, M12.

**Before:** “The dataset was collected under heterogeneous conditions in two different enclosures and various seasons. Behaviour ground truth was annotated on video sequences.”

**Proposed after:**

> We developed an XGBoost classifier for seven core behaviors using video-labeled accelerometer and magnetometer observations from seven captive female red deer at two sites. The labeled multisensor dataset comprised 30.4 h [AUTHOR INPUT: confirm whether this total includes observations subsequently excluded as Other]. Performance was evaluated using [RUN RESULT: completed outer validation design], with model selection restricted to the corresponding training data.

Keep the sample description now; complete the evaluation sentence only after the new run. Do not describe seven animals as seven independent sites or deployments.

## 2. Abstract results: distinguish the chosen configuration from the best historical score

**Source:** P013/P069/Table 1. Reviewers M02, M06, m07–m09.

**Before:** “Maximum performance was achieved with collar data downsampled to 1 Hz temporal resolution, yielding 92.1% accuracy and an AUC of 0.99.”

**Proposed after, pending the actual run:**

> Under [RUN RESULT: independent evaluation design], the selected configuration achieved an overall accuracy of [RUN RESULT] and a macro-averaged one-versus-rest ROC AUC of [RUN RESULT; specify eligible classes]. Performance varied among individuals and behavioral classes. Foraging and resting had precision/recall of [RUN RESULT], whereas running had recall [RUN RESULT] and F1 [RUN RESULT], based on [RUN RESULT: animals, bouts or annotated label runs, and test windows].

The old 92.1% is not a new independent result. The historical manuscript itself reports 95.5% for the 0.1-s configuration, so “maximum” at 1 s is inconsistent. A one-second feature output is not proof of one-hertz acquisition.

## 3. Abstract conclusion: narrow the validated scope

**Source:** P014. Reviewer M15.

**Before:** “This open-source model provides a reliable tool for researchers studying fine-scale behaviour in red deer and other ungulate species.”

**Proposed after:**

> The study provides a framework for classifying core behaviors from multisensor recordings of captive female red deer. Performance in free-ranging animals, males, other collar configurations and other species remains to be established. The workflow supports the additional validation and retraining required for these applications.

If the revised evaluation supports transfer to held-out individuals within this dataset, state that specific result separately; it does not validate new species or hardware.

## 4. Introduction: algorithms, imbalance and the study gap

**Source:** P022. Reviewers M11, m11, m12.

**Before excerpts:** “XGBoost handles imbalanced datasets more effectively, typically achieving higher accuracy”; HMMs are included in a list introduced as supervised methods; the gap is described as few open-source ungulate models.

**Proposed replacement for the algorithm/gap portion:**

> Supervised classifiers used with accelerometer data include random forests, support vector machines, artificial neural networks and gradient boosting. Hidden Markov models provide a complementary way to represent sequences of latent behavioral states and may incorporate different amounts of label information. Comparisons have already examined XGBoost and other ensemble classifiers for accelerometer-based behavior classification (Yu et al., 2021; Ladds et al., 2017). XGBoost offers a flexible regularized tree ensemble, but its performance relative to Random Forest depends on the data, features, tuning and evaluation design; class imbalance does not ensure a universal advantage. Here, we evaluate a multisensor workflow for red deer and examine the consequences of temporal feature construction and validation design for behavior-specific performance.

Retain relevant existing red-deer references, including Bar-Gera et al. (2025), after checking the complete introduction. Ladds evaluates gradient boosting, not specifically XGBoost. Do not replace a vague novelty claim with a claim that the new workflow's benefits have already been measured.

Verified primary references for the added context:

- Yu et al. (2021), *An evaluation of machine learning classifiers for next-generation, continuous-ethogram smart trackers*. [DOI: 10.1186/s40462-021-00245-x](https://doi.org/10.1186/s40462-021-00245-x).
- Ladds et al. (2017), *Super machine learning: improving accuracy and reducing variance of behaviour classification from accelerometry*. [DOI: 10.1186/s40317-017-0123-1](https://doi.org/10.1186/s40317-017-0123-1).

## 5. Study aim: separate intended applications from demonstrated transfer

**Source:** P024. Reviewer M15.

**Before:** “This tool enables behaviour-specific habitat selection and long-term, fine-scale disturbance-response assessment in red deer and can be transferred to other ungulates.”

**Proposed after:**

> We evaluate an XGBoost workflow for classifying core behaviors of red deer from accelerometer and magnetometer data. We examine how feature construction and temporal resolution affect performance and identify the data and validation requirements for applying the workflow to independent deployments.

## 6. Methods: resolve the cohort wording

**Source:** P029. Reviewer m14.

**Before:** “Three females were collared for three weeks, then another three females were recollared for the same period.”

**Proposed after, conditional on deployment records:**

> At the Podlesek research facility, six additional females were fitted with collars in two successive cohorts of three animals. Each cohort was monitored for approximately three weeks [AUTHOR INPUT: verify that these were six distinct animals and provide deployment dates].

Replace only the ambiguous cohort sentences and retain the verified site details. If these were repeated deployments of the same animals, the animal count and subsequent analyses need corresponding correction.

## 7. Methods: video selection, annotation and synchronization

**Source:** P029/P032/P036. Reviewers M12, M13, m02.

**Before:** “Total video recordings were 185 hours across day and night for all individuals.” “Only data with labelled behaviour observations were included in the analysis.”

**Proposed after:**

> Behavioral observations began at least two days after collaring. Video recordings were annotated in BORIS (version 8.27.7; Friard & Gamba, 2016) using a predefined ethogram. The available recordings comprised 185 h of [AUTHOR INPUT: camera-hours or focal-animal observation hours, with sites included]. Segments were selected using [AUTHOR INPUT: actual selection rule] and excluded when [AUTHOR INPUT: criteria]. Synchronization and quality checks yielded 30.4 h of labeled multisensor observations from seven females [AUTHOR INPUT: confirm whether this includes Other]. Supplementary Table [AUTHOR INPUT] reports each animal's contribution, site, recording dates, day/night coverage, class durations and distinct annotated bouts.
>
> Annotations were produced by [AUTHOR INPUT: number] observer(s), trained using [AUTHOR INPUT]. [AUTHOR INPUT: describe an independently double-coded subset and its agreement results, or state explicitly that agreement was not assessed.] Night-time recordings were annotated using [AUTHOR INPUT: actual illumination and visibility criteria]. Video and logger timestamps were aligned using [AUTHOR INPUT: events and clock-offset/drift method], with a residual synchronization error of [AUTHOR INPUT: measured value or explicit statement that it was not quantified]. Uncertain behavior or temporal alignment was handled by [AUTHOR INPUT].

Do not infer an 83.6% exclusion rate from 185 and 30.4 without establishing identical denominators. Several animals can share the same camera-hours. Use the blank metadata templates to document actual records, not guessed explanations.

## 8. Methods: preprocessing and temporal definitions

**Source:** P040, checked against `cv_scripts/cv_preprocess.py`, `pipeline_scripts/preprocess.py` and `helpers/utils.py`. Reviewers M04–M07, m01, m10.

**Before:** “The data were subsequently aggregated to 1 Hz, after which features were computed on non-overlapping 1-s windows.”

**Source-code finding:** The historical entry points smooth the selected sensor columns and then extract statistics over timestamp windows. They do not call the repository's one-hertz median-downsampling helper in this path. The input may already contain processed acceleration/VeDBA; its upstream provenance is a separate question.

**Proposed revised Methods, only after the described workflow is run:**

> Animal identity and recording metadata were retained separately from predictors. Raw records were assigned to the evaluation partitions before signal processing, and filtering and feature construction were applied separately within each animal, recording segment and partition. The recorded sensor frequency was [AUTHOR INPUT] Hz. Features summarized windows of [RUN RESULT] s with a stride of [RUN RESULT] s. The smoothing filter used [RUN RESULT: method, sample support, polynomial order and edge treatment] at [RUN RESULT] Hz. Missing-value transformations were fitted using training data and then applied to held-out data.
>
> Acquisition rate, feature window width and prediction interval were treated as distinct settings. For the low-rate sensitivity analysis, [RUN RESULT: retained raw samples and phase rule] were selected before new filtering and feature computation. VeDBA and any pose features were recomputed from the retained samples using [RUN RESULT: recorded definitions]. These experiments approximate reduced-rate acquisition and do not measure logger power use or establish equivalence to every hardware sampling/filtering configuration.

If only preprocessed inputs are available, replace “Raw records” with an accurate description and explicitly disclose that upstream filtering boundaries cannot be verified. Do not claim a raw low-rate experiment using a previously derived high-rate signal.

### One-sample feature wording

> Feature statistics were restricted to those defined for the available sample count. Single-sample windows supplied the observed value rather than redundant mean/median/minimum/maximum columns or estimated higher moments. For larger windows, the retained statistics and missing-value rules are listed in Supplementary Table [RUN RESULT], generated from the analysis feature definitions.

This describes the new feature-selection logic, not the historical 49-column implementation, which substituted zeros for insufficient sample support. The new feature count may change across settings and must be reported.

## 9. Methods: independent outer validation and nested tuning

**Source:** P043/P231 and `cv_scripts/cv_train.py`, `tuning/tune.py`. Reviewers M02, M03, M08, M09.

**Before:** “We employed a 25-fold repeated stratified random-split cross-validation”; LOOCV was avoided because of enclosure differences.

**Proposed after, if the default animal-holdout design is completed:**

> We evaluated performance using leave-one-animal-out cross-validation, with each of the seven females held out in turn. All observations from the held-out animal were excluded from model fitting and hyperparameter selection. Within each outer training partition, hyperparameters were selected using [RUN RESULT: three inner grouped folds if retained] and [RUN RESULT: actual trial count] Optuna trials per algorithm, optimizing [RUN RESULT: objective]. XGBoost and Random Forest used the same inner partitions, outer test observations and reported search budget. The outer test data were evaluated after model selection.
>
> We report pooled out-of-fold performance, variation among held-out animals and behavior-specific support and error rates. Uncertainty intervals were obtained by resampling whole animals' fixed out-of-fold predictions [RUN RESULT: number of draws and interval method]. These descriptive intervals are conditional on the fitted models and observed animals; they do not include complete model-refitting uncertainty or remove shared-herd and site effects. We did not treat repeated random-split scores as independent replicates for an uncorrected paired t-test.

Use the actual `stratified_group` or `blocked_time` design instead if chosen. Temporal holdout within animals answers a different question from a new-animal test. Enclosure differences motivate a limitation or sensitivity analysis; they do not justify avoiding independent evaluation altogether.

## 10. Methods: models and class imbalance

**Source:** P042/P232. Reviewers M08, M11.

**Before:** “XGBoost achieved the best accuracy and speed, outperforming the rest.”

**Proposed after:**

> XGBoost and Random Forest were compared using identical outer evaluation partitions and the same inner validation objective. Search spaces, selected parameters, random seeds and trial results are provided in [RUN RESULT: supplement/release location]. [RUN RESULT: describe actual resampling or weighting, if any; do not imply it was used when disabled.] The comparison evaluates the two configured modeling procedures under the stated search budget. Their relative performance is reported by class and animal rather than assumed from the choice of algorithm.

The historical repository configuration specifies no RF tuning search in its comparison path. A new matched search is necessary before making a stronger comparative claim.

## 11. Evaluation metrics and printed accuracy equation

**Source:** P045–P063; Eq. 3 is confirmed from the DOCX equation structure. Reviewers m03, m04.

**Before, Eq. 3:** Accuracy = TP / (TP + FP + TN + FN).

**Proposed after:**

> For multiclass predictions, accuracy was calculated as the sum of the confusion-matrix diagonal divided by the total number of evaluated observations: accuracy = Σc ncc / ΣiΣj nij. In a binary example, the equivalent expression is (TP + TN) / (TP + FP + TN + FN). We also report class-specific precision, recall and F1, together with [RUN RESULT: actual macro metrics, MCC, kappa and one-versus-rest AUC/AP outputs]. The averaging convention, test support and treatment of undefined metrics are stated with each table.

The historical evaluation code uses scikit-learn `accuracy_score`; the incorrect printed formula does not prove that accuracy was computed incorrectly. Avoid the blanket claim that AUC is universally more reliable than precision, recall or F1. Replace promised but absent confidence intervals with the actual intervals and their method, not a reconstructed interval from rounded values.

## 12. Methods and Results: importance provenance and Figure 3

**Source:** P067/P068/P241 and the embedded Figure 3. Reviewers M16, m05, m06.

**Before:** “the majority of accelerometer and partially magnetometer features, as well as VeDBA, demonstrated greater utilisation during high-intensity locomotion, primarily trotting”.

**Supported description of the historical figure:**

> Relative feature-group importance varied among behavioral classes (Fig. 3). Accelerometer-derived features had the largest normalized share in six of the seven classes, whereas VeDBA-derived features had the largest share for trotting. Magnetometer-derived features contributed more than VeDBA-derived features in each of the other six classes. These percentages describe the distribution of the plotted importance scores within each class; they do not establish absolute effects across classes or causal relationships.

**Caption that still needs provenance:**

> Fig. 3. Relative importance of accelerometer-, magnetometer- and VeDBA-derived features by behavioral class. Scores were calculated using [AUTHOR INPUT: exact method and evaluation data] and normalized within each class using [AUTHOR INPUT: denominator and treatment of negative values]. [AUTHOR INPUT: state feature-group sizes and any grouping of correlated predictors].

The repository contains a class-wise mean-absolute SHAP-style contribution script and a separate permutation-importance routine. Their existence does not establish which produced Figure 3.

**If the optional new importance analysis replaces the historical figure:**

> We jointly permuted the columns belonging to each sensor feature family across held-out feature vectors and measured the resulting decrease in recall for each class. The analysis used [RUN RESULT: subset size] held-out windows and [RUN RESULT: repetitions] permutations. Raw signed changes are retained. For a normalized display, negative mean changes were clipped to zero and the remaining positive scores were divided by their within-class sum; shares were undefined when that sum was zero. These scores describe model reliance under this perturbation and are affected by correlated inputs and combinations outside the observed data distribution.

Use that paragraph only when the new diagnostic has actually been run, with its saved settings. It is not the verified method for the old figure.

## 13. Results: window comparison and processing cost

**Source:** P069/P070/P230/P241. Reviewers M06, m07, m09, m10.

**Before:** The text says longer windows lower all metrics, calls the 1-s interval best performing, and claims approximately 100-fold more processing for 0.1 s without timings in Table 1.

**Proposed historical-results correction, if those results are retained as exploratory:**

> Under the original random-split evaluation, the 0.1-s configuration had the highest reported overall accuracy (95.5%), whereas the selected 1-s configuration achieved 92.1%. The reported running F1 scores for 0.1-, 1-, 2- and 3-s configurations were 0.63, 0.52, 0.41 and 0.42, respectively. Individual class metrics therefore did not all change monotonically with window duration. The 1-s configuration was selected as an operational compromise, rather than the configuration with maximum accuracy. These exploratory comparisons are [RUN RESULT: retained separately or replaced] by the independently evaluated sensitivity analysis.

**Proposed timing sentence:**

> Training and inference times were measured separately using [RUN RESULT: hardware, threads and software versions] with [RUN RESULT: input rows/duration, feature count and enabled output stages]. The corresponding values for each configuration are reported in Supplementary Table [RUN RESULT].

Remove the 100-fold and HPC-necessity claims unless measured comparable results support them. Verify the exact 0.1-s source value before resolving the mismatch between prose precision and the table's 0.95 rounding.

## 14. Results: correct class-specific numbers

**Source:** P218/P223 and Table 1. Reviewer m08; additional arithmetic/label checks.

**Before:** P223 claims precision and recall “>0.94” for Foraging and Resting; P218 swaps Running/Trotting precision and gives both dominant classes F1=0.95.

**Proposed corrected description of the historical 1-s table:**

> In the reported 1-s evaluation, precision, recall and F1 were 0.94, 0.94 and 0.94 for foraging and 0.92, 0.97 and 0.95 for resting. Running had precision 0.78, recall 0.39 and F1 0.52; the corresponding values for trotting were 0.75, 0.81 and 0.78. These metrics describe the retained core-class dataset under the original evaluation and should not be interpreted as new independent validation results.

Replace all numbers with final run outputs if the table is regenerated. From the historical Figure 4, Running and Trotting have 54 and 93 test observations respectively; these counts do not reveal the numbers of independent bouts or animals.

## 15. Results: RF comparison and ecological meaning

**Source:** P223. Reviewers M08–M10.

**Before:** “92.04% ... approximately 0.75% compared to RF's ... 91.15%”; “t = 33.61, p<0.001”; non-significant McNemar tests are described as robustness evidence.

**Proposed after, pending matched validation:**

> On the same outer test observations, XGBoost achieved [RUN RESULT] and Random Forest [RUN RESULT] for [RUN RESULT: metric], an absolute difference of [RUN RESULT] percentage points. Class-specific and animal-specific results are given in [RUN RESULT]. The paired comparison and uncertainty describe the procedures under the recorded tuning budget. The practical implication for [AUTHOR INPUT: ecological application] depends particularly on [RUN RESULT: relevant rare-class errors or event-detection performance], rather than overall accuracy alone.

If historical means are retained, their absolute difference is **0.89 percentage points**. Do not retain the uncorrected dependent-fold significance claim or interpret p>0.05 as demonstrated temporal stability.

## 16. Methods and Discussion: `Other` and deployment coverage

**Source:** P036/P218/P227. Reviewer M18.

**Before:** Methods labels `Other`, Results excludes it from reported metrics, and Discussion says it was removed from training.

**Proposed after:**

> The annotation scheme contained seven core classes and an additional Other category for behaviors outside those definitions. For the reported model, Other observations were [AUTHOR INPUT/RUN RESULT: retained as a class or excluded, with exact counts and durations] before [AUTHOR INPUT/RUN RESULT: stage]. Evaluation therefore covers [RUN RESULT: retained label set and coverage]. [If excluded: The reported metrics are conditional on core behaviors. During unrestricted deployment, unmodeled behaviors can be assigned to a core class, and an effective rejection mechanism has not been established by this analysis.]

A heterogeneous `Other` category may be difficult to learn, but excluding it does not eliminate those behaviors from deployment. Keep the rationale separate from measured performance.

## 17. Discussion: rare behaviors and sample limits

**Source:** P226/P234. Reviewers M10, M13, M15.

**Before:** Misclassifying running may not hinder ecology, and high-intensity predator escape is expected to produce signals leading to correct classification.

**Proposed after:**

> Rare behaviors were weakly represented in the labeled data. Their performance estimates must be interpreted alongside the number of contributing animals, annotated bouts and test observations. Confusing running with walking or trotting can affect inference about escape events and brief disturbance responses. The model should therefore not be assumed to identify such events reliably without targeted validation. Additional labeled bouts from more individuals and independent deployments are required to assess these applications.

Avoid explaining all performance differences as natural activity budgets: captive video selection, class support, sensor discriminability and annotation conditions can also contribute. Report oversampling outcomes if documented, but do not infer a universal mechanism or assume every oversampling method simply duplicates points.

## 18. Discussion: transferability and magnetometer/pose features

**Source:** P227/P235/P236. Reviewers M15–M17.

**Before:** The heterogeneous data are said to increase robustness to realistic field variability; P235 mainly addresses males; pitch and roll are not explicitly described.

**Proposed after:**

> The dataset includes seven captive females, with one animal at one site and six at the other. Site differences coincide with recording period, observation methods and group composition, limiting separation of these effects. Supplementary feeding and fixed enclosure structures may influence both behavioral frequencies and sensor signatures. Performance in free-ranging deer, males, other species and different collar designs or mounting positions remains unvalidated; such applications may require calibration, retraining and independent evaluation.
>
> Magnetometer-axis statistics depend on orientation relative to the local magnetic field. A consistent association between behavior and heading in an enclosure could therefore contribute to classification without transferring to another setting. [RUN RESULT: describe the completed acceleration-only and invariant-feature sensitivity comparisons, or state that this possibility remains untested.] Coordinate invariance alone does not demonstrate environmental robustness. Explicit pitch and roll were [AUTHOR INPUT: historical use]; their incremental contribution in the revised workflow was [RUN RESULT: measured outcome, or not evaluated], using the stated axis and collar calibration.

Do not infer an actual location shortcut from importance scores alone, or call higher moments universally rotation-invariant.

## 19. Conclusion: match the claims to the completed evidence

**Source:** P240–P242. Reviewers M02, M07, M15, m06–m09.

**Before:** High accuracy/AUC, accelerometer dominance, best-performing 1-s windows and longer deployments are presented as established general conclusions.

**Proposed after, complete only when the results exist:**

> We developed and evaluated a multisensor workflow for classifying core behaviors in captive female red deer. Under [RUN RESULT: evaluation design], performance was [RUN RESULT: principal estimates], with [RUN RESULT: class and animal variation]. The results support [RUN RESULT: specific use within the tested scope], while [RUN RESULT: rare-behavior and other limitations] constrain broader interpretation. The documented workflow enables subsequent validation and retraining on independent deployments. Transfer to free-ranging animals, males, other collars or other species, and any battery-life benefit from reduced acquisition frequency, require additional evidence.

The aim is a precise conclusion about what was tested, not a positive conclusion at any cost.

## 20. Availability, versions and references

**Source:** P247/P042/P061/P290–P291. Reviewer M01, m13.

**Before:** “Data are available from the Dryad Digital Repository: (xxx)”; unspecified software versions and mixed citation styles remain.

**Proposed after, usable only after verified release:**

> The code, analysis configuration, documented environment, permitted input data, behavioral labels, split manifests, trained evaluation models and reproduction instructions are archived at [AUTHOR INPUT: verified repository and version-specific DOI]. The release corresponds to code commit [AUTHOR INPUT] and analysis run [RUN RESULT]. [AUTHOR INPUT: state any access conditions or material that cannot be publicly distributed, with the actual access procedure.] Software versions used for the analysis are recorded in [RUN RESULT: environment record].

Until that archive exists, use an honest current-access statement rather than filling in a fictitious DOI. Fold models are evaluation artifacts. A separate all-data model is available only when the optional final-fit step is completed, and its inner selection score must not be reported as independent test performance.

Before resubmission, standardize the citation style, resolve `[26]`, replace figure/supplement placeholders, reconcile the duplicate Reimoser entries and check references missing from the main list, including the cited English 2024, Sur 2021 and Wijeyakulasuriya 2020 entries. Table S2 has now been supplied. Its Wilson/Shepard/Liebsch 2008, Bidder/Qasem/Wilson 2012, Qasem et al. 2012 and Williams et al. 2017 author/year references still need verified full entries; see the [additional-document audit](additional-review-audit.md). The newer shared drafts and source-version decisions are in [additional-review.html](../validation_studio/static/additional-review.html).

## Final integration checks

Use the [reviewer matrix](reviewer-response-matrix.md) to verify all 32 comments after integrating approved passages. Update the abstract, Results, tables, figures and conclusion from the same final run. Distinguish sample count, animal count and bout count; distinguish data limitations from code fixes. Write the response letter in past tense only for work actually completed, and leave author-fact and archive fields open until verified.
