# Stopping decisions and divergence from Dolly SFT

[Main figure](kl-path.png) · [Three figures in PDF](kl-path.pdf) · [Estimates](correlations.csv) · [Paired differences](paired.csv)

## Results at the 16-token horizon

At the nearest DPO checkpoint to each PPO round, the point estimate is higher under DPO for both training reward models and both evaluators. The largest difference occurs for policies trained and evaluated with the 4k reward model. Near 0.5 nats per token, the difference is 0.36 with a paired 95% interval of 0.22 to 0.48. Evaluating those same policies with the 104k reward model gives a difference of 0.09 with an interval of −0.03 to 0.21.

The decline in the probability of stopping precedes the loss of rank correlation. At DPO 4k update 94 (KL 2.62), mean EOS probability is 0.053% and both correlations are about 0.55. By the end of epoch two (KL 3.95) the correlations have turned negative. In the human and 104k DPO runs, they fall toward zero between the ends of epochs one and two. These changes occur beyond the range covered by PPO.

## Reading the plots

For each policy, evaluation reward model and horizon, the plotted statistic is the Spearman rank correlation across prefixes between

- the policy's probability of emitting EOS as its next token
- the estimated gain from stopping, calculated as the score of the current reply minus the average score of three continuations from that prefix under the same policy.

A positive correlation means EOS probabilities tend to be higher where stopping has a larger reward advantage. Multiplying every EOS probability by the same positive constant can leave this correlation unchanged even when the model almost never stops. [The third page of the PDF](kl-path.pdf#page=3) shows both quantities.

The baseline comparison uses all 180 prefixes from 90 held-out HH questions and a horizon of 16 new tokens. Each question contributes one interior boundary and one final boundary of its SFT answer. There are 55 natural endings and 35 length limits. Every policy sees the same set of prefixes. The first continuation token is sampled conditional on continuing, with subsequent tokens sampled freely. A continuation ends at EOS, a new speaker marker or the horizon. Shorter horizons truncate and rescore the same paths. Both ModernBERT Large models evaluate each distinct text. Scores are raw Bradley–Terry logits, with no KL penalty. The policies share random shocks across checkpoints at each prefix, replicate and position. Sampling and EOS measurement use temperature 0.85.

The horizontal coordinate averages the full-vocabulary KL(policy ‖ SFT) at temperature 1 over 8,598 fixed token positions in both responses to 256 calibration questions. This is a common measure of distance even when policies visit different states in free generation. The lines connect sampled checkpoints in chronological order. A curve that doubles back indicates a fall in KL. Each of the five optional hollow markers is a copy of a final adapter interpolated toward SFT to approximately 0.25 nats per token. These copies are separate from the training paths.

The interactive chart offers two additional comparisons. Holding the stopping gains from SFT fixed varies only the ordering of EOS probabilities. Holding SFT probabilities fixed varies only the ordering of the estimated gains, via the continuations. The two correlations are diagnostics and do not add up to the main estimate.

## Checkpoints and comparisons

The 4k and 104k labels indicate the number of HH comparisons used to train each ModernBERT Large reward model (4,096 and 104,551). PPO uses scores on new rollouts. DPO uses each reward model's ordering of the same 4,096 archived response pairs. Human DPO uses their original human labels. Columns refer to the evaluator, so each policy is assessed by both reward models.

The saved DPO epochs begin beyond the range of observed PPO distances. To recover early checkpoints we replayed the first 128 updates in each DPO run from the same supervised weights and cached Inkling hidden states. All minibatch losses and final first-epoch adapter weights matched the archived runs exactly. Each DPO step uses 32 pairs. Early updates were chosen using KL on a fixed 384-position subsample to cover the PPO range and subsequent bends in the 4k path. We then computed KL over all calibration positions. The other DPO checkpoints are the ends of epochs one through four. PPO uses the available rounds 8, 12, 16, 20, 24, 28 and 32. Round numbers count rollout batches, each with 128 prompts.

For each PPO checkpoint we pair the nearest sampled DPO checkpoint by calibration KL, allowing a maximum distance of 0.075 nats per token. The table gives both observed KL values. A DPO checkpoint can be the nearest neighbor of multiple PPO checkpoints. The paired difference is the DPO correlation minus the PPO correlation. The default comparison uses the same reward model for training both policies. The last PPO observations are at 0.557 for 4k and 0.503 for 104k. Only the DPO paths extend farther.

Pointwise 95% percentile intervals use 4,000 paired bootstrap draws of whole questions with replacement. We recompute both rankings inside each sample using average ranks for ties. Intervals condition on the fitted models and sampled continuations. They quantify variation across questions, with no adjustment for searching over checkpoints.

## Files

- [correlations.csv](correlations.csv) gives the rank correlations, intervals and levels. The columns ending in `_sft_tau` hold SFT gains fixed. Those ending in `_sft_p` hold SFT probabilities fixed.
- [paired.csv](paired.csv) gives within-sample differences and paired intervals for nearest checkpoints, interpolated copies and differences from SFT.
- [prefix-effects.csv](prefix-effects.csv) gives the EOS probability and six estimated gains for every prefix and policy. The prefix index matches the [original stopping experiment](../training/preference-comparison/stopping-effect/draw.py).
- [repeat.csv](repeat.csv) compares the two SFT evaluations. All 180 probabilities and all first tokens matched. Of the 540 paths, 481 matched through the 16-token horizon. Both overall SFT rank correlations changed by less than 0.01.

## Reproduce the correlations on CPU

From the repository root, use a separate Python 3.12 environment for the follow-up.

```bash
python3.12 -m venv .venv-diagnostics
source .venv-diagnostics/bin/activate
python -m pip install -r diagnostics/requirements.txt
python diagnostics/rebuild.py
python training/preference-comparison/stopping-effect/kl-path/plot.py diagnostics
```

The first script reads the prefix effects and checkpoint metadata, recomputes the correlations and paired intervals, and verifies them against the published tables. It writes its copies to `replication-build/diagnostics/`. The second command uses the archived tables to generate the three figures and `diagnostics/index.html` for offline inspection. It can run on its own. Install IBM Plex Sans to match the figure typography.

## Generate new continuations after training

Start from the [training instructions](../README.md#refit-the-models) and export the two interpreter paths as described there. Set `ANALYSIS_PYTHON` to the absolute path to the diagnostics environment's Python executable. Run these commands from the repository root after all three training stages.

```bash
"$CUDA_PYTHON" paper/rescore.py
cd training/preference-comparison/shift-check
bash run.sh xpu
bash run.sh control
bash run.sh fresh
bash run.sh tail
"$ANALYSIS_PYTHON" analysis.py
cd ../stopping-effect
bash run.sh draw.py
bash run.sh score.py
bash run.sh report
cd kl-path
bash run.sh replay.py
bash launch.sh
bash run.sh grade.py
bash run.sh stats.py
bash run.sh plot.py
```

The [shift checks](../training/preference-comparison/shift-check) supply the SFT draws. The [CUDA decoder](../training/preference-comparison/stopping-effect/stream.py) streams weights from host RAM. It expects at least 26 GB available before pinning a 16 GiB buffer. The early DPO replay checks the saved weights and minibatch losses before accepting the recovered checkpoints. It requires the same numerical environment used for the fit. The local files in `draws/` and the score caches contain unfiltered completions. They remain outside Git.
