# SafeChat Research
**Domain Transfer and Input-Conditioned Expert Fusion for Offensive Language Detection**  
Asiya Erkinkyzy · Fatima Zinel

This repository contains a reproducible course research project using OLID Task A (English offensive-language classification, OFF vs NOT), including the initial sparse experiments, frozen external-domain encoders, actual supervised neural training, and two fusion comparisons. It does not claim a new global state of the art.

## Measured results
Eight supervised runs across five checkpoint families were completed. The official test contains 860 tweets (620 NOT, 240 OFF). Earlier experiment metrics are preserved in `results/final_metrics.csv`; the additional GPU experiment is in `results/boost_metrics.csv`.

| Configuration | Selection macro-F1 | Test macro-F1 | Test accuracy |
|---|---:|---:|---:|
| Jigsaw RoBERTa adapted (seed 42; validation-selected) | 80.87% | 81.75% | 85.58% |
| Fixed learned blend (initial experiment) | 80.81% | 82.54% | 85.93% |
| SafeChat adaptive gate (initial experiment) | 80.75% | 82.22% | 85.93% |
| TimeLMs-large (seed 42) | 77.92% | 82.32% | 86.16% |
| DeBERTa-v3-base (seed 42) | 78.33% | 82.35% | 85.58% |
| Regularized logit stacking (additional experiment) | 79.25% | **82.60%** | 85.35% |

The selection rule uses only the held-out 594-example selection subset. The highest observed test score is descriptive, not the selected model. The additional model's observed test maximum is +0.06 percentage points above the prior maximum (paired descriptive 95% bootstrap interval -1.83 to +2.05 pp). The historical 83.20% reference remains higher. No significant improvement or current SOTA is claimed. The three repeated seed pairs show that run-to-run performance can vary.

![Additional model comparison](figures/boost_comparison.png)
![Eight training runs](figures/boost_training.png)

## Repository structure
- `train.py`, `transfer.py`, `onnx_expert.py`, `onnx_extra.py`: original baselines and transferred models.
- `neural.py`: supervised fine-tuning, including TimeLMs-large and DeBERTa.
- `adaptive.py`: original model fusion.
- `boost_eval.py`: family-level averaging, learned regularized mixture, logit stacking, and evaluation.
- `verify.py`, `verify_boost.py`, `plot_results.py`: verify and visualize saved results.
- `results/`: measured scores, test predictions, split IDs, metrics, calibration metadata, and per-run logs.
- `notebooks/`: Colab reproduction for original and additional experiments.
- `figures/`: measured comparison and training figures.

## Reproduce results without GPU
Python 3.12 recommended.
```bash
pip install -r requirements.txt
python verify.py
python verify_boost.py
python plot_results.py
```
Verification independently recomputes macro-F1 and accuracy from saved predictions. This uses recorded predictions, not a fresh training run.

## Train and evaluate
Open the notebooks in Colab and select a T4 GPU. The original notebook restores the measured CPU and original GPU results by default; turn off the reuse flag and use a fresh working directory to rerun the original models. The additional notebook restores the measured original runs and trains the five additional runs. Model training is sequential; it does not use test labels for fitting or threshold selection.

Additional GPU runs can also be executed from this repository:
```bash
python neural.py large --seed 42 --batch 4
python neural.py deberta --seed 42 --batch 8
python neural.py modernbert --seed 43 --batch 8
python neural.py jigsaw --seed 43 --batch 16
python neural.py timelms --seed 43 --batch 16
python boost_eval.py
python verify_boost.py
python plot_results.py
```
The original 18-configuration comparison remains separate from the 15-configuration follow-up. Do not overwrite the earlier recorded metrics by running the original fusion with additional models present.

## Dataset and pretrained model sources
- OLID (official Task A): https://sites.google.com/site/offensevalsharedtask/olid
- OLID source mirror: https://github.com/OceanSnape/OLID
- Davidson et al.: https://github.com/t-davidson/hate-speech-and-offensive-language
- External checkpoints: https://huggingface.co/bsgcasa/toxic-talking-detector ; https://huggingface.co/Xenova/toxic-bert ; https://huggingface.co/onnx-community/roberta_toxicity_classifier-ONNX
- Supervised adaptation: https://huggingface.co/cardiffnlp/twitter-roberta-base-2022-154m ; https://huggingface.co/cardiffnlp/twitter-roberta-large-2022-154m ; https://huggingface.co/answerdotai/ModernBERT-base ; https://huggingface.co/s-nlp/roberta_toxicity_classifier ; https://huggingface.co/microsoft/deberta-v3-base
- Published reference: Markov & Daelemans (2021), *Improving Cross-Domain Hate Speech Detection by Reducing the False Positive Rate*, Table 2, https://www.clips.uantwerpen.be/~walter/papers/2021/markov+2021a.pdf
- ModernBERT (ACL 2025): https://aclanthology.org/2025.acl-long.127/
- DS-LoRA (2025): https://doi.org/10.3390/sym17071076
- Gated BERT/subword model (2026, separate evaluation split): https://doi.org/10.48084/etasr.14025

Raw tweets and model weights are not redistributed. The original dataset and model terms apply.

## Contributions
- **Asiya Erkinkyzy:** data preparation, split auditing, model training, and experiment execution.
- **Fatima Zinel:** related-work review, results analysis, interpretation, and report writing.

## Limitations
The official test had been inspected before the additional experiment, so this is an exploratory follow-up rather than a fresh blind benchmark. Checkpoint and model selection use disjoint validation roles. Five normalized test texts overlap the fitting set; the original sensitivity analysis excludes them separately. Pretraining overlap cannot be guaranteed absent. Results are on one benchmark, and the sample of repeated seeds is small. Human review is necessary for moderation decisions.
