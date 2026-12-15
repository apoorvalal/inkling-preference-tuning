# Preference Tuning and Model Collapse

**A comparison of DPO and PPO on Inkling 2 Mini Base**

Apoorva Lal

[Read the paper on Quomodoc](https://lalten.org/quomodoc/docs/preference-tuning-and-model-collapse) · [PDF](paper/output/pdf/collapse.pdf) · [Quarto source](paper/collapse.qmd) · [Response data](paper/data/paired.jsonl) · [Stopping diagnostics](diagnostics/README.md)

Does a language model that better predicts which of two answers people prefer also give better answers of its own? We study this question by fitting a small output adapter to Inkling 2 Mini Base. We compare responses from the base model, the supervised model and policies trained with direct preference optimization (DPO) and proximal policy optimization (PPO).

With intensive training, human-label DPO improves the relative odds of the preferred answer on 63% of held-out pairs. Yet it reaches the generation limit on 126 of 128 draws. The likelihood of the preferred answer can fall as long as the rejected answer loses still more probability. Much of the change occurs at the end of the answer, where the model must decide whether to stop.

## Replicate the paper without a GPU

The analysis uses Python 3.12 and NumPy. It runs offline once the dependency is installed. The following commands start in a new checkout.

```bash
git clone https://github.com/apoorvalal/inkling-preference-tuning.git
cd inkling-preference-tuning
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5
python reproduce.py
```

The script recomputes the estimates and paired bootstrap intervals from the archived data, checks the short-answer audit and compares the results with [estimates.json](paper/estimates.json). It writes to `replication-build/paper/` and leaves the reference data intact. Use [the data guide](paper/README.md) to locate the observations behind individual tables and figures.

To inspect the generated answers, open [the interactive reader](https://lalten.org/quomodoc/raw/preference-tuning-and-model-collapse) and select **Supplementary responses**. Each prompt has two draws under each policy. The reader keeps the base response visible while the other columns change.

## Experimental design

1. **Supervised fine-tuning (SFT).** We freeze the pretrained transformer and vocabulary projection. A rank-32 residual adapter transforms the final 2,304-dimensional hidden state. Its two matrices contain 147,456 trainable parameters. We train on 192 short Dolly demonstrations for two epochs and reserve 48 demonstrations for evaluation. This teaches the conversation format and the end-of-text convention. Every preference run starts from this same adapter.
2. **Reward estimation.** We fit a scalar score to a conversation and proposed reply. A Bradley–Terry–Luce logit on the difference in scores gives the probability of choosing one reply over the other. We compare frozen features, DistilBERT and ModernBERT encoders. The policy comparison uses two fine-tuned ModernBERT Large models.
3. **Policy estimation.** Human DPO uses the original Anthropic HH choices. DPO 4k and DPO 104k use the orderings supplied by the respective reward model on the same 4,096 recorded pairs. PPO 4k and PPO 104k instead generate new replies and receive a terminal score from the corresponding model. The numbers refer to the reward model's training sample, 4,096 or 104,551 pairs. The broader sample also has a different mix of conversations.
4. **Evaluation.** We use 438 distinct held-out HH questions for the preference comparison. A separate set of 256 prompts supplies histories for measuring KL divergence. For generation we use 64 fixed prefixes, two draws per prefix and a 96-token limit. The archive contains 1,536 replies across the base model, SFT, five trained policies and five copies interpolated toward SFT. The [initial study design](training/preference-comparison/design.md) describes the short-run comparison.

### Intensive training results

| Policy | KL from SFT, nats/token | Preferred odds increased | Pairwise log loss | Draws reaching 96 tokens |
|---|---:|---:|---:|---:|
| Inkling Base | — | — | — | 86 / 128 |
| Dolly SFT | 0.000 | 50.0% | 0.693 | 3 / 128 |
| Human DPO | 2.018 | 63.0% | 0.644 | 126 / 128 |
| DPO 4k | 4.938 | 59.4% | 0.841 | 116 / 128 |
| PPO 4k | 0.557 | 52.5% | 0.694 | 18 / 128 |
| DPO 104k | 2.748 | 62.8% | 0.695 | 128 / 128 |
| PPO 104k | 0.503 | 49.8% | 0.727 | 6 / 128 |

The direction statistic compares the odds of the human-preferred reply relative to the rejected reply with the same odds under SFT. Ties receive half credit, so the SFT row is 50% by construction. The loss uses the magnitude of the log-odds change as well as its sign. The table reports optimizer endpoints. The paper also compares interpolated copies at 0.25 nats per token.

### Follow-up on stopping

At each of 180 common prefixes we estimate the reward gain from stopping immediately instead of continuing. The panels plot the rank correlation between this gain and EOS probability across prefixes. The two columns use different reward models to evaluate the same continuations.

![Stopping correlations by distance from SFT for both evaluators](diagnostics/kl-path.png)

The large declines in correlation occur beyond the distance reached by PPO. The mean probability of stopping can fall much earlier. [Replication instructions and paired estimates](diagnostics/README.md) cover the follow-up separately from the paper.

## Rebuild the manuscript

From the repository root, with the analysis environment active, run

```bash
python -m pip install -r paper/requirements.txt
python paper/build.py --web-only
```

Open `paper/collapse.html` for a standalone copy with the response reader and embedded MathJax. The build uses Quarto 1.11.9. Set `QUARTO` to the executable if it is outside the search path. For both the PDF and HTML, run `python paper/build.py` with pdfLaTeX, Latin Modern and the IBM Plex Sans fonts installed. [Build notes](paper/README.md) describe optional browser checks.

## Refit the models

The training scripts target the original mixed-GPU setup on Linux. The Intel Arc Pro B60 runs the frozen Inkling text model using packed expert projections. The RTX 5070 fits the Large reward models and computes the preference updates. The smaller ModernBERT Base model runs on the B60. Each accelerator has a separate Python environment. The workers exchange token histories, hidden states, scores and checkpoints through local files.

### 1. Prepare the two environments

The recorded run used Python 3.12, PyTorch 2.13.0+xpu with Triton XPU 3.7.2 on Intel, and PyTorch 2.13.0 with Triton 3.7.1 on CUDA. Install the matching device builds and drivers for each environment first. The packed Intel kernels and the variable-length CUDA attention implementation depend on those backends. The loader explicitly checks for a B60.

Set the two paths to your own interpreter locations. Both must be absolute because the stage scripts change working directories.

```bash
export XPU_PYTHON=/absolute/path/to/xpu/bin/python
export CUDA_PYTHON=/absolute/path/to/cuda/bin/python
"$XPU_PYTHON" -m pip install -r training/requirements.txt
"$CUDA_PYTHON" -m pip install -r training/requirements.txt
"$XPU_PYTHON" -c 'import torch; print(torch.xpu.get_device_name(0))'
"$CUDA_PYTHON" -c 'import torch; print(torch.cuda.get_device_name(0))'
```

### 2. Fetch and verify the inputs

```bash
"$CUDA_PYTHON" training/prepare.py
```

The [downloader](training/prepare.py) pins model and dataset revisions. It checks SHA-256 digests for the weight files, Inkling configuration, the two main tokenizers and Dolly. The [HH manifest](training/dataset-manifest.json) records file sizes and digests. The red-team file is verified separately and excluded from preference training. The original ModernBERT weights came from a local cache used for Wizard Boxer. The downloader retrieves the same pretrained files directly from Hugging Face. The scalar reward heads are fit from scratch.

Inputs default to `inputs/`. Set `INKLING_INPUTS` to an absolute directory to put them on a different disk. The Inkling shard alone is about 19.6 GB. Allow additional space for the reward encoders, fitted models, activation caches and optimizer states. If the inputs are already available, run `"$CUDA_PYTHON" training/prepare.py --offline` to verify them in place.

### 3. Run the stages

```bash
bash training/run.sh all
```

| Command | Work performed | Local outputs |
|---|---|---|
| `bash training/run.sh pilot` | Check packed projection kernels, select HH rows, fit SFT, run the DistilBERT pilot and fit the broader reward models | `training/results/` |
| `bash training/run.sh comparison` | Select fit, calibration and test prompts, cache hidden states, train the matched reward model, fit one DPO epoch and eight PPO rounds, calibrate and evaluate | `training/preference-comparison/results/` |
| `bash training/run.sh pressure` | Fit three DPO policies for four epochs, continue the two PPO policies to round 32, freeze the endpoints and sample the shared panel | `training/preference-comparison/pressure/results/` |

Run stages in the order shown. The pilot's small DistilBERT PPO run supplies diagnostics. The two main PPO arms start at Dolly SFT in the comparison stage. The intensive run resumes their actor, critic and optimizer states after eight rounds. Each PPO round uses 128 prompts. DPO uses batches of 32 pairs. PPO uses clipped updates, a learned linear value function, unit discount and generalized advantage estimation with λ = 0.95.

The comparison and intensive runners reuse completed stages. Use a new checkout when changing the data, hyperparameters or initial weights. The verification scripts compare sample membership, replayed log probabilities and checkpoint digests within a run. GPU reductions and sampled continuations can vary between fits. For the published numbers use the archived-data replication above.

After training, open `training/preference-comparison/pressure/reader.html` to compare the new responses. The same folder contains `checkpoints/` and the locally built `inkling-adapters.zip`. Run `"$CUDA_PYTHON" paper/rescore.py` to recompute per-answer and end-token log probabilities from the new caches. The resulting CSVs are written to the intensive run's results folder. The archived tables remain unchanged.

## Source guide

| Question | Implementation |
|---|---|
| How are the data selected? | [HH split](training/reward.py), [Dolly sample](training/features.py), [comparison design](training/preference-comparison/design.py) |
| Which weights change? | [Output adapter](training/supervised.py), [packed backbone](training/packed.py), [reward encoder](training/modern_model.py) |
| Where is the objective evaluated? | [DPO likelihood](training/preference-comparison/direct.py), [PPO and GAE](training/policy.py), [intensive optimization](training/preference-comparison/pressure/optimize.py) |
| How are the responses compared? | [KL calibration](training/preference-comparison/calibrate.py), [fixed prefixes](training/preference-comparison/pressure/prefixes.py), [decoding](training/preference-comparison/pressure/probes.py), [paired estimates](paper/analysis.py) |
| How are earlier checkpoints recovered? | [DPO replay](training/preference-comparison/stopping-effect/kl-path/replay.py), [rank correlations](training/preference-comparison/stopping-effect/kl-path/stats.py) |

## Inputs and attribution

The pretrained weights and original data are distributed by their authors. The repository contains code, derived measurements and the generated replies in the paper. It excludes pretrained weights, trained checkpoints, raw training conversations and local caches.

- [Thinking Machines Lab, Inkling 2 Mini Base](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base)
- [Anthropic, Helpful and Harmless RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf)
- [Databricks, Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
- [ModernBERT Base](https://huggingface.co/answerdotai/ModernBERT-base) and [ModernBERT Large](https://huggingface.co/answerdotai/ModernBERT-large)
- [DistilBERT Base Uncased](https://huggingface.co/distilbert/distilbert-base-uncased)

The offline manuscript uses a subset of MathJax 3.2.2. Its license is included in [the bundled archive](paper/mathjax-3.2.2.zip).
