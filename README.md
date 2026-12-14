# OrgPhosRate

Machine-learning prediction of the **phosphorescence rate constant kp** (s⁻¹) of purely organic room-temperature phosphorescence (RTP) emitters from molecular structure.

kp = Φp / (Φisc · τp). The model predicts log10 kp from a SMILES string.

## Installation

```bash
pip install -r requirements.txt
```

The released model uses physics-informed descriptors computed with RDKit, so no quantum-chemistry software is needed. The graph neural network benchmark (`src/mpnn_benchmark.py`) additionally needs Chemprop and PyTorch.

## Predict kp

`src/predict.py` uses the trained model in `results/kp_model.joblib`.

```bash
# one or more molecules, SMILES in quotes
python src/predict.py "O=C1c2ccccc2Sc2ccccc21" "c1ccc2c(c1)[nH]c1ccccc12"
# a CSV with a column called "smiles"
python src/predict.py -i examples/predict_example.csv -o my_predictions.csv
```

The output gives the predicted log10 kp and kp (s⁻¹), the molecular class and an applicability-domain warning where relevant. When the training data are present in `data/`, it also gives the nearest training molecule and its Tanimoto similarity.

## Rebuild the kp models

`notebooks/OrgPhosRate_rebuild_kp_models.ipynb` rebuilds the training set, the seven-model comparison, the released model and the 77 K external test from the curated dataset in `data/`, compares the results with the values reported in the manuscript and predicts kp for new molecules. It runs in Google Colab (*File → Open notebook → GitHub*) or in Jupyter.

The same steps can be run from the command line, starting from the curated dataset (about 5 minutes on a laptop without the graph network):

```bash
cd src
python build_training_set.py     # training rows and structures
python benchmark_models.py       # seven-model comparison: grouped CV, LOCO, 77 K test
python mpnn_benchmark.py         # optional: D-MPNN (needs chemprop, torch)
python data_variants.py          # training-pool variants and uncertainty calibration
python train_kp_models.py        # released model, y-scrambling, learning curve
python evaluate_external.py      # 77 K external predictions
```

## Make the figures

After the models have been rebuilt (previous section), the figures of the manuscript and Supporting Information are
drawn from `data/` and `results/`:

```bash
cd src
python make_figures.py           # all figures (PNG and PDF) and OrgPhosRate_figure_metadata.xlsx in figures/
python export_figure_data.py     # optional: source data of every figure panel in figure_data/
```

`python make_figures.py --print-defaults` lists every style setting (fonts, sizes, colours, axis ranges, file
formats); change any of them with `python make_figures.py --config style.json`.

## Contents

| Folder | Contents |
|---|---|
| `data/` | curated dataset `orgphosrate_kp_dataset.csv` and related tables (columns in `data/README.md`) |
| `results/` | released model `kp_model.joblib`, model summary and benchmark tables |
| `notebooks/` | notebook that rebuilds the kp models |
| `examples/` | example input for `predict.py` |
| `src/` | all code, including the figure scripts |

## Licence

Code under MIT (`LICENSE`). Data under CC BY 4.0 (`LICENSE-DATA.md`).

## Citation

If you use this code or data, please cite it using `CITATION.cff`. A citation for the paper will be added on publication.
