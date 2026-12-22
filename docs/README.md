# Deer Studio documentation

[Back to Deer Studio](../README.md) · [Changes by version](../CHANGELOG.md) · [Study citation](../CITATION.cff) · [Software and dataset license](../LICENSE)

| I want to… | Start with |
| --- | --- |
| Get the application running | [Windows and Linux setup, macOS limitations, upgrades and troubleshooting](install.md) |
| Make a first prediction and practice training | [First study walkthrough](first-study.md) |
| Match my logger export to the importer | [Column names, calibration and timing](recordings.md#columns) · [Wildbyte formats](recordings.md#wildbyte-and-ddmt-binary-files) |
| Bring in an observer’s field log | [Observation CSV](recordings.md#separate-observations) · [Which seconds count?](field-engine.md#compare-observations) |
| Work with a long deployment | [Choose dates first](recordings.md#import-a-time-interval) · [Batch inference](field-engine.md#batch-inference) · [Memory and disk limits](field-engine.md#resource-use) |
| Learn from my own animals | [Label rules, animal holdouts and additional training](field-engine.md#train-on-your-own-animals) |
| Interpret my results | [Evaluate a model](field-engine.md#explore-the-scores) · [Export file dictionary](field-engine.md#read-the-exports) · [DDMT ethograms](field-engine.md#load-predictions-in-ddmt) |
| Estimate processing time | [Measure this computer](field-engine.md#workflow-benchmark) |
| Revisit the red deer study | [Files by individual](../example_data/README.md) · [Fitted models](../models/README.md) · [Methods, uncertainty and limitations](full-cv.md) |
| Check the analysis independently | [Recompute scores and verify original inputs](full-cv.md#reproduce-the-evidence) · [Run the nested search from the archive](../reproduction/README.md) · [Development checks](testing.md) |

## How to use the help in the app

Hover over a setting or move to it with Tab for a short explanation. Select a circled **i** to open a guide for that part of the workflow. **Help** collects the controls available on the current screen. On a touchscreen, tap the icon or the Help button. Press Escape or choose **Close help** to return to your work.

## Files worth keeping

Keep the unmodified logger exports and annotation records outside the installation directory. Record the app version, operating system and settings. Archive the run’s `analysis.json`, `provenance.json`, `feature_definitions.csv` and the tables used in your analysis. Keep both model files together. For resumable work, [back up the whole workspace](install.md#data-and-upgrades).

The study package separates original inputs, deployment fits and independent test predictions. The [results guide](full-cv.md) explains the distinction. When sharing bundled data, follow the [license](../LICENSE) and include the relevant metadata. Check permissions for your own inputs and remove sensitive file paths and identifiers before sharing.
