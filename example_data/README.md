# Example data

This folder contains small example datasets packaged as ZIP archives.

## Contents

- `red_deer_examples.zip`: Example input for inference (CSV inside).

## Usage

Unzip the archive and pass the extracted CSV to the inference script.
For example:

```bash
unzip example_data/red_deer_examples.zip -d example_data/red_deer_examples
python pipeline_scripts/inference.py
```

The notebook `run_example_inference.ipynb` shows an end-to-end example.
