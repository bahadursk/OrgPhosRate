# OrgPhosRate

Machine-learning prediction of the **phosphorescence rate constant kp** (s⁻¹) of purely organic room-temperature phosphorescence (RTP) emitters from molecular structure.

kp = Φp / (Φisc · τp). The model predicts log10 kp from a SMILES string.

> **Status:** this repository accompanies a manuscript in preparation. The curated dataset, trained models, results and figures will be released here when the paper is published. The code is available now.

## Installation

```bash
pip install -r requirements.txt
```

The main model also needs GFN2-xTB through the `tblite` package (listed in `requirements.txt`). The `fast` model needs only RDKit.

## Predict kp

`src/predict.py` needs the trained models in `results/`, which will be released with the paper.

```bash
cd src
# one or more molecules, SMILES in quotes
python predict.py "O=C1c2ccccc2Sc2ccccc21" "c1ccc2c(c1)[nH]c1ccccc12"
# a CSV with a column called "smiles"
python predict.py -i ../examples/predict_example.csv -o my_predictions.csv
# fast model without xTB
python predict.py -i my_molecules.csv --model fast
```

The output gives the predicted log10 kp and kp (s⁻¹), the molecular class, the model used and an applicability-domain warning where relevant.

## Licence

Code under MIT (`LICENSE`). Data, once released, under CC BY 4.0 (`LICENSE-DATA.md`).

## Citation

If you use this code, please cite it using `CITATION.cff`. A citation for the paper will be added on publication.
