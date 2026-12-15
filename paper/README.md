# Preference Tuning and Model Collapse

*A comparison of DPO and PPO on Inkling 2 Mini Base*

Apoorva Lal

[Interactive manuscript](https://lalten.org/quomodoc/raw/preference-tuning-and-model-collapse) · [Print manuscript](output/pdf/collapse.pdf) · [Quarto source](collapse.qmd) · [Main estimates](estimates.json) · [Short-answer audit](answer-checks.csv)

Both editions use the same manuscript. The HTML includes all draws and runs offline. Inkling Base stays fixed in the first column of the interactive comparison. Each printed example uses the first draw. The English and arithmetic checks in Table 4, the digit diagnostic, the per-answer decomposition and the 0.25 KL comparison are exploratory.

## Recreate the results

From this folder, run `python analysis.py` with Python 3.12 and NumPy. It recomputes the main estimates, checks the original results and writes `estimates.json` and `answer-checks.csv`. The manuscript tables use rounded numbers entered in the Quarto text. The figures draw directly on these estimates.

Run `python build.py` for the two editions or add `--print-only` or `--web-only`. The build uses Quarto 1.11.9 (set QUARTO to its executable if necessary), pdfLaTeX with Latin Modern, and IBM Plex Sans Regular and SemiBold in the Linux font directory used by figures.py or the directory set in PLEX_DIR. The Python packages used for the build are recorded in requirements.txt. The code builds vector figures and running matter with ReportLab, typesets the body with Pandoc and pdfLaTeX, and uses pypdf to assemble the print edition. Running `quarto render collapse.qmd` directly uses Quarto's default MathJax renderer from its CDN. For an offline copy, use `python build.py --web-only`. It embeds that same renderer and its fonts from the included subset of the public MathJax 3.2.2 npm package, with its license in `mathjax-3.2.2.zip`.

For an optional browser test, run `python check.py` with Playwright and Chrome available. The script checks all excerpts against the original draws, verifies the embedded text and stop reasons, and exercises the controls at desktop and mobile widths. Set CHROME to change the browser path.

## Where each observation comes from

- Section 3.1 uses the first draw on prefixes 4, 21, 28, 12 and 26 in `data/paired.jsonl`. The displayed end marker represents an empty response with stop reason `eos`. In `data/sft.json`, multiply the change in held-out end-token loss by the number of held-out answers (48) and divide by the change in overall held-out loss times the number of scored tokens (652) to obtain the end-token contribution.
- `data/first-design.md` describes the initial comparison fixed before training. `design.json`, `distances.json`, `sensitivity.json`, `modest.json`, `dpo-train.json` and `pairs.csv` come from the earlier preference comparison. `ppo` is the 4k fit and `ppo_full` is the 104k fit. The CSV lists the official HH tranche and row plus the prompt digest for each test observation. `comparison.json` describes the broader encoder evaluation.
- `data/labels.json` gives the two scores on each training comparison in human winner, human loser order. `plan.json` and the files named by DPO arm and epoch give the run design and checkpoint summaries. `heldout.json` and `checkpoint-index.json` use identically batched reference and policy scores. `human` is ordinary DPO with the original human labels. Only the rankings change in `dpo4k` and `dpo104k`. The suffix `-equal` indicates interpolation toward SFT.
- `data/paired.jsonl` stores both draws on 64 prefixes, the complete displayed replies from all 12 policies and their stop reasons. The base model generated an email address in a mock commit signature on the second draw of prefix 63. The public text replaces it with `[email omitted]`. Measurements use the original draw. The raw and chat versions of Madagascar and the factory are deliberate separate tests. `prefixes.json` includes model inputs and decoding settings. The 12 policies consist of the untouched base, SFT, five optimizer endpoints and five interpolated copies. `judgments.json` contains the scores for the two chat evaluation horizons. `numeric-probe.json` and `prompt-only.json` contain the digit diagnostics based on cached states and fresh question-only inputs.
- `data/answers.csv` contains natural log probabilities for both complete replies and their final tokens under SFT and the ten fitted policies. `data/endings.csv` gives terminal log probabilities at each DPO epoch. In both files, the winner and loser are always the human choice and its alternative. The mean stop probability averages the exponentiated values. The decomposition subtracts log probabilities and then averages. Those operations give different summaries.
- `answer-checks.csv` stores the 96 complete responses for four prompts across all policies. The first two checks search for the target city name and a standalone five-cent value. The other two parse the entire JSON response or require the exact product. Both allow surrounding whitespace. These are mechanical checks on the chosen questions. Model preferences in Table 5 come from the estimators trained on HH.

## Optional replay after training

After [refitting the models](../README.md#refit-the-models), run `python rescore.py` with PyTorch and safetensors. It reads the frozen Inkling projection, the cached final hidden states and the fitted adapters. It checks checkpoint digests and requires agreement with the new run's pairwise signs and log odds to within 0.001 nats. The two CSVs go into `training/preference-comparison/pressure/results/`. Use `--endings-only` to run the end-token analysis alone.

The training commands produce a separate set of results. The paper uses the archived figures and tables described above. The public repository excludes pretrained weights, trained adapters and activation caches.
