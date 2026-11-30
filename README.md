# BATATA — Biotic Attack Targeting Algorithm for Tuberosum Analysis

BATATA is a machine learning tool that predicts which of 12 potato pathogens are likely to activate a given lncRNA during a biotic stress response, based on k-mer frequency composition of the input sequence.

The tool is available as a web application (Flask) with a bilingual interface (English / Portuguese).

**Author:** Christian Domingues Sanchez

---

## How it works

For each pathogen, BATATA trains an independent binary classifier that learns to distinguish lncRNAs differentially expressed during infection (positive class) from a randomly sampled background of non-responsive lncRNAs (negative class). The input sequence is converted into a k-mer frequency vector, reduced via SelectKBest + PCA, scaled with StandardScaler, and classified. Probabilities are calibrated with Platt scaling (sigmoid) to avoid 0%/100% extremes.

**Pipeline (v4):**

```
Sequence → k-mer frequencies (K=2..6)
         → SelectKBest (100 features, ANOVA F)
         → PCA (50 components)
         → StandardScaler
         → Classifier (per-pathogen best)
         → CalibratedClassifierCV (sigmoid)
```

The best K and classifier for each pathogen were selected by 5-fold stratified cross-validation across 9 classifier families and K=2..6 — totaling 540 combinations evaluated.

---

## Classifiers evaluated

GaussianNB, BernoulliNB, QDA (Quadratic Discriminant Analysis), SVC_RBF, NuSVC_RBF, Logistic Regression, KNN (k=5), Random Forest (100 trees), MLP (100 hidden units)

Candidate classifiers were first screened with [LazyPredict](https://github.com/shankarpandala/lazypredict), which identified QDA as a top candidate alongside GaussianNB — both generative models that work well in high-dimensional spaces with limited positive samples.

---

## Results (5-fold CV, pipeline v4)

| Pathogen | Type | K | Model | F1 | ROC-AUC | MCC |
|---|---|:---:|---|:---:|:---:|:---:|
| Alternaria solani | Fungus | 3 | GaussianNB | 0.6735 | 0.7433 | 0.345 |
| Globodera spp | Nematode | 4 | GaussianNB | 0.6875 | 0.7141 | 0.304 |
| Leptinotarsa decemlineata | Insect | 4 | GaussianNB | 0.6543 | 0.6369 | 0.220 |
| Meloidogyne javanica | Nematode | 2 | KNN | 0.5879 | 0.5610 | 0.052 |
| Pectobacterium carotovorum | Bacterium | 4 | LogisticRegression | 0.6167 | 0.6838 | 0.239 |
| Phytophthora infestans | Oomycete | 2 | SVC_RBF | 0.6626 | 0.6758 | 0.262 |
| Potato virus A | Virus | 2 | GaussianNB | 0.6283 | 0.5881 | 0.136 |
| Potato virus Y | Virus | 5 | QDA | 0.6613 | 0.6270 | 0.200 |
| Ralstonia solanacearum | Bacterium | 5 | QDA | 0.6644 | 0.6495 | 0.237 |
| Spongospora subterranea | Protist | 4 | GaussianNB | 0.6519 | 0.6544 | 0.229 |
| Streptomyces scabies | Actinobacterium | 4 | QDA | 0.6619 | 0.6626 | 0.235 |
| Synchytrium endobioticum | Fungus | 3 | GaussianNB | 0.6518 | 0.6543 | 0.255 |
| **Mean** | | | | **0.6502** | **0.6542** | **0.243** |

MCC = Matthews Correlation Coefficient. All metrics are means over 5-fold stratified CV with preprocessing fitted inside each fold.

---

## Data

BATATA was trained on the [PotatoBSLnc](https://www.sdklab-biophysics-dzu.net/PotatoBSLnc/) database — a public resource of lncRNAs differentially expressed in potato (*Solanum tuberosum*) under biotic stress.

- **Total sequences:** 18,636 lncRNAs
- **Positive class:** lncRNAs with log₂FC > 1 (up-regulated ≥ 2-fold) in the differential expression analysis for each pathogen
- **Negative class:** lncRNAs absent from that pathogen's differential expression table, randomly sampled (1:1 ratio with positives)

The raw data is **not included** in this repository. Set the environment variable `BATATA_DATA_PATH` to point to your local copy of the PotatoBSLnc dataset before running the application or retraining (default: `data/potato_data/`, which is git-ignored).

### Sample sequences

A small demo file — [`data/sample_lncRNAs.fa`](data/sample_lncRNAs.fa) — bundles 15 real potato lncRNAs (a subset of PotatoBSLnc) so the **"random sequence"** button works out of the box without the full dataset. When `BATATA_DATA_PATH` points to the complete PotatoBSLnc FASTA, the app uses that instead and the random button draws from all 18,636 sequences.

---

## Setup

**Requirements:** [Conda](https://docs.conda.io/en/latest/miniconda.html) (Miniconda or Anaconda)

```bash
# 1. Create and activate the environment
conda env create -f environment.yml
conda activate batata

# 2. Run the application
python app.py
```

Then open **http://localhost:5000** in your browser.

For a production server, models load at import time, so any WSGI server works:

```bash
gunicorn -w 2 -b 0.0.0.0:5000 app:app
```

Alternatively, use the run script:

```bash
./run.sh

# With a custom data path:
BATATA_DATA_PATH=/path/to/potato_data ./run.sh
```

## Command-line interface (no web server)

For batch or headless use, `predict_cli.py` scores sequences from the terminal
using the same models and preprocessing as the web app:

```bash
# a FASTA file -> table of probabilities on stdout
python predict_cli.py sequences.fa

# save to CSV, show only each sequence's highest-scoring pathogen
python predict_cli.py sequences.fa -o results.csv --top

# a single raw sequence
python predict_cli.py --sequence ATCGATCG...

# from stdin
cat sequences.fa | python predict_cli.py -
```

Output is CSV: `id, length, <one column per pathogen, %>, top_pathogen, top_probability_%`
(with `--top`, just `id, length, top_pathogen, probability_%`).

---

## Retraining

To retrain all 12 models from scratch:

```bash
# Set the path to the PotatoBSLnc dataset
export BATATA_DATA_PATH=/path/to/potato_data

python src/train.py
```

Models are saved to `models/saved/` and the best configuration updated in `models/best_models_config.json`.

---

## Project structure

```
BATATA-ML/
├── app.py                  # Flask web application (entry point)
├── environment.yml         # Conda environment definition
├── requirements.txt        # pip requirements (alternative to conda)
├── run.sh                  # Convenience startup script
│
├── templates/
│   └── index.html          # Web interface (EN / PT-BR)
│
├── data/
│   └── sample_lncRNAs.fa   # 15 demo lncRNAs (PotatoBSLnc subset) for the random button
│
├── models/
│   ├── saved/              # Trained .pkl files (60 files: 5 per pathogen)
│   └── best_models_config.json  # Best K, classifier and all CV metrics
│
├── predict_cli.py          # Command-line interface (batch scoring)
├── src/
│   ├── core.py             # Shared k-mer features, validation, model loading (app, CLI, training)
│   └── train.py            # Full training pipeline (grid search, save models)
│
├── results/
│   └── resultados_modelos_batata.csv  # Final consolidated metrics (all pathogens)
│
├── article/                # not versioned (pending publication)
└── docs/                   # not versioned (pending publication)
```

---

## Citation

If you use BATATA in your research, please cite:

> Sanchez, C.D. (2025). *BATATA: Biotic Attack Targeting Algorithm for Tuberosum Analysis — a machine learning tool for lncRNA classification under biotic stress in Solanum tuberosum.* [Manuscript in preparation]

---

## License

The BATATA source code is released under the [MIT License](LICENSE).
