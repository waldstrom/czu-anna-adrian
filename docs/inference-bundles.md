# Preserving final red deer models

Each completed CV stage with `deployment.fit_final` enabled saves
`inference_bundle.zip` in its own output directory. Keep the stage identifier,
its analysis result and the archive SHA-256 together. The result's
`inference` object lists the available estimators and the prediction class order.
Six-class models group Running and Trotting into Fast locomotion. A seven-class
model can report them separately.

## How the final estimator is fitted

After fixing all held-out predictions, the engine runs a separate inner search
across the whole data set, using the configured validation groups and tuning
budget. It fits the selected estimator, median imputer and label encoder on
all eligible windows. The search score in `deployment_fits.json` is for
selection only. Keep the outer-fold results for reporting performance of the
procedure. External validation is still needed before deployment.

The archive includes the final joblib files, resolved settings, ordered features
and dropped columns, class map, package versions, input checksum and the
Python implementation for offline inference. It excludes all fold models,
training CSVs and sensor excerpts. Review configuration metadata before
distributing anything. SHA-256 checks detect changes. They cannot attest to
the source of an untrusted model. Load only archives from a trusted source.

## Predict from an unlabelled CSV

Verify the downloaded archive against the SHA-256 recorded by the workbench.
Extract it to a clean directory and use the recorded Python version in an
isolated environment. From that directory, select a model listed in
`manifest.json` and supply a new output path.

```sh
python -m pip install -r requirements.txt
python predict.py xgboost recording.csv predictions.csv
```

Replace `xgboost` with `random_forest` for the RF model. The manifest lists
required sensor and timing columns. Use `--columns headers.json` to map names,
for example `{"acc_x":"Ax","acc_y":"Ay","acc_z":"Az"}`. Match training units,
axis order, sampling, session boundaries and timestamp policy. Centered features
require complete recorded context, including later samples. VeDBA is derived
from the acceleration axes where enabled. Supplied VeDBA and labels are ignored.
Only models trained without magnetometry accept recordings without those axes.

The CSV contains predictions and class probabilities for each usable window.
The companion metadata JSON identifies the training data, input and model by
SHA-256, maps probability columns to labels and lists warnings. Predicted
probabilities are uncalibrated and there is no unknown-behavior detector.

For future hosting, install a reviewed, read-only bundle on the service and keep
the chosen estimator under operator control. Accept sensor records only.
User-uploaded model files or Python code must never be executed.
