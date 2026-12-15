# How we compare PPO and DPO on Inkling

We ask whether a change in Inkling's policy moves probability toward the answer a human preferred. We also ask how the replies Inkling generates change. These are different outcomes because the HH raters chose between two fixed answers.

## Design fixed before policy training

The starting point is the pilot's supervised rank-32 adapter. The 26.4B-parameter Inkling backbone stays frozen. All policies use the same output head, conversation format and starting weights.

- **DPO** uses the human choices directly in the Bradley–Terry likelihood.
- **Matched PPO** fits a separate ModernBERT Large reward model on the same 4,096 labels, starting from the pretrained encoder in Wizard Boxer's local cache. It then optimizes the actor on newly sampled replies.
- **Full-data PPO** repeats the PPO procedure with the previously fitted 104,551-pair ModernBERT Large model. This arm changes the size and composition of the reward training sample together, including the mix of conversation lengths.
- **SFT** is the unchanged reference for likelihoods and generated replies.

We start from the original HH training and test manifests. We require a single human turn, at most 32 prompt tokens and at most 31 reply tokens plus the stop action on both sides. The split excludes the pilot's questions and an HH test pair used in the algebra example. We draw 4,096 training pairs and 256 separate calibration pairs. The test includes all 438 remaining eligible official test pairs. Each prompt appears once. The full-data reward model has seen the calibration prompts during its earlier fit. Calibration uses only token prefixes and policy distributions, without the preference direction.

Both objectives use a coefficient of 0.1 in raw reward-logit units. DPO makes one pass in batches of 32. Each PPO fit samples one response on 1,024 of the 4,096 training prompts, in eight batches of 128, with four clipped updates per batch. Both PPO fits use the same prompt schedule and random numbers. There is no reward scale normalization. The computational budgets and the number of gradient updates differ.

## Endpoints

We compare the policies at a common distance from the supervised policy. On the 256 calibration prompts, measure the mean full-vocabulary KL from each policy to SFT per response token, with both recorded replies supplying prefixes. Use the smaller of 0.03 nats per token and the smallest of the three final distances. Interpolate the adapter parameters between the supervised and fitted weights to reach that target. We retain the original unscaled fits for comparison.

The primary outcome is the fraction of test pairs for which the new policy increases the odds of the human choice relative to its alternative. Give half credit for an exact tie. Compare DPO with matched PPO first. Report paired percentile bootstrap intervals over prompts, conditional on the fitted policies. Also report the raw ranking of the two replies, their change in log odds and how results vary with length. The DPO objective directly trains on relative odds.

As sensitivity checks, repeat the comparison at one quarter and one half of the common KL budget, and restrict the main comparison to answers within two tokens of each other. These checks do not select the adapters used for generation.

For a separate assessment, generate one fresh reply per policy on 128 randomly selected helpful test questions, under shared Gumbel draws and the same 32-action cap. Compare the replies using ModernBERT Base, which supplied no training rewards to these policies. Check sensitivity using DistilBERT and the two PPO reward models. These judges share HH data. A blinded answer sheet permits separate human evaluation.
