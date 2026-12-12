# Deep Learning on a Healthy Data Diet: Finding Important Examples for Fairness

[![AAAI 2023](https://img.shields.io/badge/AAAI%202023-paper-blue)](https://arxiv.org/abs/2211.11109) [![arXiv](https://img.shields.io/badge/arXiv-2211.11109-b31b1b.svg)](https://arxiv.org/abs/2211.11109) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chandar-lab/healthy-data-diet/blob/main/healthy_data_diet_AAAI23.ipynb) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official code for **[Deep Learning on a Healthy Data Diet: Finding Important Examples for Fairness](https://arxiv.org/abs/2211.11109)** (AAAI 2023)
by Abdelrahman Zayed, Prasanna Parthasarathi, Gonçalo Mordido, Hamid Palangi, Samira Shabanian, and Sarath Chandar.

**TL;DR:** We quantify how much each training example contributes to fairness, and keep only the most useful examples to reduce gender bias in text classifiers.

<p align="center"><img src="images/Healthy_diet_recipe.png" width="450"></p>

## How it works

1. **Generate counterfactual examples** by swapping gendered words in the training data.
2. **Score each example's importance for fairness** using the GE score.
3. **Train on a pruned version of the original data plus the most important counterfactual examples.**

Classifiers are built on 🤗 [Hugging Face Transformers](https://github.com/huggingface/transformers).

## Getting started

### Option 1 — Google Colab (recommended)

Click **Open in Colab** above and follow [`healthy_data_diet_AAAI23.ipynb`](healthy_data_diet_AAAI23.ipynb). Enable a GPU runtime first.

### Option 2 — Run locally

Tested with Python 3.12 (CPU works for a quick test; use a GPU for full runs).

```bash
git clone https://github.com/chandar-lab/healthy-data-diet.git
cd healthy-data-diet
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

(`main.py` extracts `bias_datasets_AAAI23.zip` into `./data` automatically.)

The repo only ships model configs, so download the pretrained weights once (same as the "Downloading BERT and RoBERTa models" cell in the notebook):

```bash
python -c "from transformers import BertForSequenceClassification as B, RobertaForSequenceClassification as R; B.from_pretrained('bert-base-cased').save_pretrained('./saved_models/cached_models/bert-base-cased'); R.from_pretrained('roberta-base').save_pretrained('./saved_models/cached_models/roberta-base')"
```

Example run (Experiment 1 in the notebook): train a biased model, score each training example's importance for fairness with GE, then train the debiased model.

```bash
python main.py --dataset Twitter --seed 1 --classifier_model bert-base-cased --CDA_examples_ranking GE --compute_importance_scores True
```

On the full Twitter data this takes a few hours on CPU, so use a GPU for real runs. Results (metrics and per-example importance scores) are written to `results/arxiv_2/<run-name>/output/`. wandb runs offline by default, so you don't need a wandb account.

### Other datasets

`bias_datasets_AAAI23.zip` contains Twitter (plus the madlib evaluation sets).

**Wikipedia** (the data used in this paper, with GE/EL2N/GraNd/forgetting scores and the balanced training set) is in this repo's [release](https://github.com/chandar-lab/healthy-data-diet/releases/tag/v1.0-artifacts):

```bash
curl -L -o wiki_datasets_AAAI23.zip https://github.com/chandar-lab/healthy-data-diet/releases/download/v1.0-artifacts/wiki_datasets_AAAI23.zip
unzip -o wiki_datasets_AAAI23.zip -d ./data
```

**Jigsaw** files with the expected names are in the [EAT release](https://github.com/chandar-lab/EAT/releases/tag/v1.0-artifacts). They were preprocessed for a later paper, so they may differ slightly from the files used in this paper. Jigsaw needs a high-RAM machine.

The original Jigsaw validation and test sets from this paper, downsampled to 12,500 comments each, are also in this repo's release as `jigsaw_downsampled_AAAI23.zip` (the code doesn't load these file names automatically).

```bash
curl -L -o eat_bias_datasets.zip https://github.com/chandar-lab/EAT/releases/download/v1.0-artifacts/bias_datasets.zip
unzip -o eat_bias_datasets.zip 'Jigsaw_*' -d ./data
```

## Citation

```bibtex
@inproceedings{zayed2023deep,
  title     = {Deep Learning on a Healthy Data Diet: Finding Important Examples for Fairness},
  author    = {Zayed, Abdelrahman and Parthasarathi, Prasanna and Mordido, Gon{\c{c}}alo and Palangi, Hamid and Shabanian, Samira and Chandar, Sarath},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {37},
  year      = {2023}
}
```

## Contact

Questions or issues? Please [open an issue](https://github.com/chandar-lab/healthy-data-diet/issues) or email [Abdelrahman Zayed](https://abdelrahmanzayed.github.io) (abdel.zayed.1@gmail.com).
