# Weeks 5–12 · Post-training

[Curriculum](../README.md) · [HTML checklist](weeks-5-12-post-training-track.html) · [Review the foundations](4-week-dl-plan.md)

Expand a day to see the exercises. To track progress, download the HTML checklist and open it in your browser.

[Setup](#setup) · [Week 5](#week-5) · [Week 6](#week-6) · [Week 7](#week-7) · [Week 8](#week-8) · [Week 9](#week-9) · [Week 10](#week-10) · [Week 11](#week-11) · [Week 12](#week-12) · [Study notes](#study-notes)

## Setup

### One evening of setup

So that Week 5 starts on the model, not on drivers. These five items are also checkboxes on the last card of the 4-week plan.

<ol>
<li><strong>WSL2 + CUDA.</strong> Install Ubuntu on WSL2 and the NVIDIA CUDA-on-WSL driver; confirm <code>nvidia-smi</code> inside WSL. vLLM, flash-attention and bitsandbytes all assume Linux.</li>
<li><strong>Environment.</strong> Python 3.11 venv: torch, transformers, datasets, peft, trl, accelerate, bitsandbytes, vllm, sentence-transformers, lm-eval, wandb. Pin versions in <code>requirements.txt</code> the first time everything works.</li>
<li><strong>Rental account.</strong> RunPod, Lambda or Vast with a payment method and an SSH key saved; a startup script that installs the same requirements, pulls your repo and logs into W&amp;B. Test it once with a 5-minute box so the first real rental isn't a setup session.</li>
<li><strong>Repo layout.</strong> Two repos, not five: <code>post-training/</code> (folders <code>sft/</code>, <code>dpo/</code>, <code>distill/</code>, <code>grpo/</code>, <code>evals/</code>, <code>repro/</code>; Weeks 5, 6, 7 and 9 all land here) and <code>agent/</code> (Week 8). Notes stay in <code>deep-learning-foundations/notes/</code>. Large checkpoints and datasets stay out of git.</li>
<li><strong>CLAUDE.md additions.</strong> Keep the existing tutor rules (the daily Python block is already in there as of 2026-09-01) and add two modes:</li>
</ol>

```text
# New modes
- plan <experiment> — before I rent a GPU: make me write hypothesis, configs,
  metric, expected result and kill criteria. Refuse to help launch without them.
- critique <report> — act as a skeptical reviewer: unsupported claims,
  missing baselines, noise vs effect, what I should have ablated.
# Rental rule
- Anything estimated > 1 hour on the 4070 Super gets a 15-minute local smoke
  test first, then a rented box. Never rent without a plan-mode write-up.
```

## Week 5

**SFT stack**

Fine-tune open models properly: tokenizer and chat templates, data curation with loss masking and a checked generated slice, LoRA from the inside, full fine-tune memory math, then a quick DPO and a distillation run while the pipeline is warm. Base models from 2026-11-09: Qwen3-0.6B and Qwen3-1.7B, which are text-only and have a reasoning block (&lt;think&gt; tags) in their chat template. On Day 29, check whether a newer small text-only model exists before starting. Everything here runs locally except the 1.7B comparison and probably the full fine-tune. Everything from Weeks 5, 6, 7 and 9 lives in ONE repo, <code>post-training</code> (folders sft/, dpo/, distill/, grpo/, evals/, repro/). Early code will be mid; the rebuild days rewrite it, and a reviewer judges the repo the day they open it.

<details>
<summary><strong>Day 29</strong> · Smoke test + tokenizers + the reasoning block · 4h 40m · LOCAL</summary>

<ul>
<li><strong>Python · 15m</strong> — <code>typing</code> hints on function signatures; <code>pathlib.Path</code> (<code>read_text</code>, <code>/</code> joins). Unlocks: every script this week.</li>
<li><strong>Build · 2h 30m</strong> — Prep evening already done (see Before Day 29), so start on the model: smoke test — load Qwen3-0.6B in WSL2, generate 3 samples, confirm the GPU is used. Then teach tokenization: BPE merges (write the merge loop yourself for 20 merges on one paragraph; this replaces the old Day 20 tokenizer option), special tokens, chat templates (apply_chat_template), why pad≠eos matters. New on 2026-11-09, the reasoning block: Qwen3's template lets the model write text between &lt;think&gt; tags before its answer. Render the same chat with enable_thinking on and off and diff the two strings token by token. Then 6 tokenizer exercises Claude generates (count tokens, round-trip, template diffs, find the token where reasoning ends and the answer starts).</li>
<li><strong>Theory · 45m</strong> — Read HF chat-templating docs + a BPE explainer. quiz on BPE, vocab size vs sequence length, why tokenization leaks into eval, and why a reasoning block changes what you score (the answer only) and what you train on.</li>
<li><strong>Classical ML · 30m</strong> — Logistic regression from scratch in NumPy: gradient, training loop, decision boundary. Explain the loss to Claude.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium (arrays/hashing refresh).</li>
<li><strong>Commit · 10m</strong> — week5/day29_tokenizers.py + notes/env.md (exact install commands that worked).</li>
</ul>

</details>

<details>
<summary><strong>Day 30</strong> · Instruction data: curation, masking, packing · 4h 40m · LOCAL</summary>

<ul>
<li><strong>Python · 15m</strong> — reading and writing jsonl (<code>open</code> + <code>json.loads</code> per line); <code>collections.Counter</code> for length stats. Unlocks: data.py.</li>
<li><strong>Build · 2h 15m</strong> — Assemble a 5–10k-example instruction set: a clean public subset plus a generated, checked slice for one task you care about. Pick a task whose answers a program can check (a number, a passing test). Hand-write 50 seed examples, have a model generate variations, run the check on each one, then accept, repair or discard it, and report the three counts in the dataset card. This replaces the 200 hand-written examples (changed 2026-11-09; Beam builds its training data with the same loop, report pp. 25–26). Write preprocessing: chat template, loss masking on assistant turns only, a written decision on whether reasoning tokens get loss, packing with attention to boundaries, length stats. Write a dataset card (source, filtering, licence, known issues).</li>
<li><strong>Build · 45m</strong> — Dedup and quality filter on the same set: exact + near-duplicate removal (MinHash over the instruction text), a small quality classifier (logistic regression on 300 examples you label yourself), and a before/after size table in the dataset card. Pangram, Reflection AI and Scale all name this exact skill.</li>
<li><strong>Theory · 45m</strong> — InstructGPT paper (SFT section only) + LIMA abstract/figure 1. quiz: why mask user turns, what packing breaks, how much data SFT actually needs. Plus the FineWeb-Edu quality-classifier write-up (how a tiny classifier filters a corpus). Then skim the Beam report pp. 22–23 (sections 2.2.4 and 2.2.5, dedup and packing): the same two steps at full scale.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium (two pointers).</li>
<li><strong>Commit · 10m</strong> — week5/data.py + data/CARD.md.</li>
</ul>

</details>

<details>
<summary><strong>Day 31</strong> · LoRA from the inside + first SFT run · 4h 40m · LOCAL</summary>

<ul>
<li><strong>Python · 15m</strong> — <code>@property</code> and <code>__repr__</code>; <code>nn.Parameter</code> versus a plain tensor attribute. Unlocks: lora.py.</li>
<li><strong>Build · 2h 30m</strong> — Implement a LoRA linear layer in plain PyTorch (A, B, scaling, merge/unmerge); verify forward/backward against peft. Freezing layers is taught here (moved from the old Day 11): the base weights get requires_grad_(False) and only A and B train. Then run LoRA SFT on Qwen3-0.6B with TRL SFTTrainer: W&amp;B logging, eval loss, 5 qualitative samples before/after. Local: est. ~45–60 min, scaled from the old 0.5B figure because this model is about 1.5 times its size.</li>
<li><strong>Theory · 45m</strong> — LoRA paper §4–5. quiz on rank, alpha, which modules to target, why LoRA trains fast but isn't free at inference. Plus the questions moved from the old Day 11: when to fine-tune vs freeze, learning rates for pretrained layers, catastrophic forgetting.</li>
<li><strong>Classical ML · 30m</strong> — Regularization: L1 vs L2, bias–variance on a toy polynomial fit; why weight decay ≠ L2 under Adam.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium (sliding window).</li>
<li><strong>Commit · 10m</strong> — week5/lora.py (with test) + week5/sft_lora.py + W&amp;B link in README.</li>
</ul>

</details>

<details>
<summary><strong>Day 32</strong> · Scale and compare: 1.7B LoRA vs 0.6B full fine-tune · 4h 25m · RENT ~0.5 GPU-h · ~$1–3 (old estimate)</summary>

<ul>
<li><strong>Python · 15m</strong> — <code>**kwargs</code> pass-through to a library call; <code>dataclasses.asdict</code> for logging a config. Unlocks: the comparison script.</li>
<li><strong>Build · 2h 45m</strong> — Write the experiment plan first (plan mode): configs, metric, expected deltas. Do the memory math by hand for a full fine-tune of Qwen3-0.6B, which is really 751,632,384 parameters — weights, grads, optimizer states (fp32 AdamW ≈ 6 GB of states; 8-bit ≈ 1.5 GB), activations — and predict whether it fits in 12 GB. Then run it with 8-bit Adam + gradient checkpointing + sequences ≤1k: smoke-test locally first, and if the estimate is over an hour (likely at this size) run it on the rented box. Rent one A100 for the LoRA-on-1.7B comparison (est. ~40 min). Compare eval loss, samples, tokens/sec, peak memory against your prediction; record LR choices (LoRA vs full). Also pick the anchor paper today: one published small-scale number that the Day 46 SFT / DPO / distilled / GRPO comparison will be run against with the same hyperparameters, metric and seed count. Preferred from 2026-11-09: an RL gain on GSM8K at small scale (nanochat's chat_rl.py is RL on GSM8K, and Stanford CS336's last assignment trains a model to reason on math problems with SFT and RL). Otherwise a DPO-vs-SFT win rate or a data-quality effect. Write it in <code>PLAN.md</code>. Week 9 adds seeds to this comparison; it does not start a new project.</li>
<li><strong>Theory · 45m</strong> — Training memory math: weights, grads, optimizer states, activations; what checkpointing and 8-bit Adam save. quiz: fit-or-not for 5 model/optimizer combos on 12 GB.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium (binary search).</li>
<li><strong>Commit · 10m</strong> — week5/compare.md with the table; checkpoints kept off-repo.</li>
</ul>

</details>

<details>
<summary><strong>Day 33</strong> · Rebuild from memory + SFT debug drill · 4h 40m · LOCAL</summary>

<ul>
<li><strong>Python · 15m</strong> — pytest fixtures and <code>pytest.approx</code>. Unlocks: tests for the rebuilt LoRA layer.</li>
<li><strong>Build · 2h 30m</strong> — Blank file: rebuild the LoRA layer and a manual SFT loop (no TRL) from memory; review. Debug drill — Claude injects: wrong chat template, loss not masked, pad==eos, LR too high for full FT, truncation cutting the assistant turn, packing across examples without resetting attention, thinking switched on at eval but off in training. Diagnose from loss/samples only; log each in notes/debug-patterns.md. Afterwards, diff your manual loop against nanochat's chat_sft.py and write down each difference.</li>
<li><strong>Theory · 45m</strong> — quiz 10 across the week.</li>
<li><strong>Classical ML · 30m</strong> — Decision trees and gradient boosting: how a split is chosen, why boosting works, when GBDTs beat nets.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium (linked list).</li>
<li><strong>Commit · 10m</strong> — week5/day33_rebuild.py + debug-patterns update.</li>
</ul>

</details>

<details>
<summary><strong>Day 34</strong> · DPO and distillation while the pipeline is warm · 4h 25m · LOCAL</summary>

<ul>
<li><strong>Python · 15m</strong> — <code>functools.partial</code>; <code>tqdm</code> over a DataLoader; a second, frozen model run under <code>torch.no_grad()</code>. Unlocks: dpo.py and distill.py.</li>
<li><strong>Build · 1h 15m</strong> — DPO, short version (half the day from 2026-11-09). Use a public binarized preference subset of 3–5k pairs; no generated pairs today. Run DPO (LoRA) on the 0.6B SFT checkpoint with TRL; log reward margins. It trains unattended (est. ~45–60 min), so start the next block while it runs. The pairwise win-rate vs SFT with an API judge moves to Day 38, where the judge is built and calibrated.</li>
<li><strong>Build · 1h 30m</strong> — Distillation (new 2026-11-09): train a small student model to match a larger teacher model's next-token probabilities. Teacher: your fine-tuned 1.7B from Day 32, frozen. Student: the base 0.6B, not your SFT checkpoint, trained with LoRA at the same rank as the Day 31 run, so the distilled row can be compared with the SFT row. Data: a 2k-example subset of the Day 30 set. Write the loss yourself: KL divergence between the teacher's and the student's distributions at every assistant-token position. Check first that the two tokenizers match. Memory is part of the exercise: one batch of outputs is 4 sequences × 512 tokens × 151,936 vocabulary entries × 4 bytes ≈ 1.2 GB per model, so predict what fits in 12 GB before running (a smaller batch, shorter sequences, or the loss computed in chunks, which is what Beam does, report p. 62). Log the KL and the student's eval loss, and add the distilled model as a row next to base / SFT / DPO.</li>
<li><strong>Theory · 45m</strong> — First 20 min, DPO paper: what each term of the loss is (the reference model, beta, the log-probability ratio); quiz on length bias and why DPO can overfit to the preference set. The full derivation from the KL-regularized objective is optional reading now. Then 25 min on KL divergence: compute it by hand for two 3-token distributions, in both directions, and say which direction your loss uses. Beam's version is harder: the student writes its own text and the teacher scores it (report pp. 60–62: read 4.3 and 4.3.1, skim the rest).</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium (trees).</li>
<li><strong>Commit · 10m</strong> — week5/dpo.py + week5/distill.py + results table (base / SFT / DPO / distilled).</li>
</ul>

</details>

<details>
<summary><strong>Day 35</strong> · Week 5 review · 3h</summary>

<ul>
<li><strong>Review · 30m</strong> — Write the distillation loss from two sets of logits, cold, and compute one 3-token KL by hand. Then say in two sentences what the DPO loss compares.</li>
<li><strong>Review · 30m</strong> — Rewrite the LoRA layer from memory; diff against Day 31.</li>
<li><strong>Review · 30m</strong> — quiz 10 across SFT / DPO / distillation. Misses → notes/gaps.md.</li>
<li><strong>Review · 30m</strong> — notes/sft-findings.md: one table (base / SFT-LoRA / SFT-full / DPO / distilled) with eval loss and cost; the win-rate column is filled on Day 38. This is résumé material.</li>
<li><strong>Review · 40m</strong> — OSS: list 3 good-first-issues in TRL, LitGPT or verifiers (Prime Intellect's library for RL environments; Ramp's evals posting names it). Check each repo's merge rate first: on 2026-11-09 lm-evaluation-harness had merged 0 pull requests in 31 days with 654 open, so it is off the list, while verifiers had merged 159. Pick one, reproduce it locally today, and comment on the issue to claim it. The PR itself opens on Day 40; the goal is two merged PRs by Week 11.</li>
<li><strong>LeetCode · 20m</strong> — Redo one LeetCode from the week, cold.</li>
</ul>

</details>

## Week 6

**Evals harness**

The differentiator. Serve models fast, run standard benchmarks, then build your own harness with pass@k, a calibrated LLM judge, and real statistics — and use it to score Week 5's models. The harness is a package inside the post-training repo, not a separate repo. Open your first open-source PR this week so review time runs in the background, and ship application wave 1 on Saturday with what you have.

<details>
<summary><strong>Day 36</strong> · vLLM + lm-evaluation-harness · 4h 40m · LOCAL</summary>

<ul>
<li><strong>Python · 15m</strong> — <code>subprocess.run</code> with an argument list; a <code>time.perf_counter()</code> timing helper. Unlocks: the serving benchmark.</li>
<li><strong>Build · 2h 30m</strong> — Serve the 0.6B and the 1.7B with vLLM in WSL2 (budget an hour for first-run CUDA/torch mismatches); measure tokens/sec vs HF generate at batch 1/8/32. Recall your Day 20 KV cache in two sentences, then teach continuous batching. At the end of the block launch lm-evaluation-harness unattended — gsm8k, arc_easy, an ifeval subset × base / SFT / DPO / distilled (subsample anything over ~1 h) — and collect tomorrow. Before trusting any number, check how the harness treats the reasoning block: only the answer should be scored.</li>
<li><strong>Theory · 45m</strong> — lm-eval design: log-likelihood vs generative tasks, few-shot formatting, why numbers differ across harnesses. HELM intro.</li>
<li><strong>Classical ML · 30m</strong> — Probability I: conditional probability, Bayes, expectation; 8 problems out loud.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium (graphs BFS).</li>
<li><strong>Commit · 10m</strong> — week6/lm_eval_results.csv + serving notes.</li>
</ul>

</details>

<details>
<summary><strong>Day 37</strong> · Your own harness v0 + pass@k · 4h 25m · LOCAL</summary>

<ul>
<li><strong>Python · 15m</strong> — <code>@dataclass(frozen=True)</code> for a task spec; <code>hashlib</code> for cache keys. Unlocks: the harness runner.</li>
<li><strong>Build · 2h 45m</strong> — First 30 min: collect and tabulate the overnight lm-eval results, rerun anything that failed. Then build evals/: task spec (prompt template, n samples, metric), runner over vLLM, jsonl results store, caching. Implement the unbiased pass@k estimator (Codex paper) and a code task with unit tests (MBPP subset). Run it on your four models (base, SFT, DPO, distilled). Score the answer only: strip the reasoning block before checking.</li>
<li><strong>Theory · 45m</strong> — Codex paper pass@k section; contamination and decontamination. quiz: why pass@1 at temperature 0 lies. Then a 15-minute check (added 2026-11-09): n-gram overlap between your Day 30 training set and your eval items. Beam removes a training document that contains 30% or more of an eval sample's distinct 13-grams (report p. 22).</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium (graphs DFS).</li>
<li><strong>Commit · 10m</strong> — evals/ package with tests for pass@k.</li>
</ul>

</details>

<details>
<summary><strong>Day 38</strong> · LLM-as-judge, calibrated · 4h 40m · LOCAL</summary>

<ul>
<li><strong>Python · 15m</strong> — <code>itertools.product</code> for position-swapped pairs; <code>random.Random(seed)</code>. Unlocks: judge.py.</li>
<li><strong>Build · 2h 30m</strong> — Write a rubric for your Week 5 task; pairwise judging with position swap and tie handling; hand-label 50 items yourself and measure judge agreement (Cohen's kappa); track cost and latency per judgment. Decide what the judge is and isn't trusted for. Then run the DPO-vs-SFT pairwise win-rate on 100 prompts here (moved from Day 34).</li>
<li><strong>Theory · 45m</strong> — MT-Bench / 'Judging LLM-as-a-judge' biases (position, verbosity, self-preference). quiz.</li>
<li><strong>Classical ML · 30m</strong> — Probability II: variance, CLT, confidence intervals; 8 problems.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium (heap).</li>
<li><strong>Commit · 10m</strong> — evals/judge.py + judge-agreement.md.</li>
</ul>

</details>

<details>
<summary><strong>Day 39</strong> · Statistics for evals · 4h 25m · LOCAL</summary>

<ul>
<li><strong>Python · 15m</strong> — vectorized NumPy: <code>rng.choice(..., size=)</code>, <code>np.percentile</code>. Unlocks: bootstrap CIs in stats.py.</li>
<li><strong>Build · 2h 45m</strong> — Add bootstrap CIs over items, paired comparison (SFT vs DPO on the same items), variance across sampling seeds, and a 'how many items do I need' power calculation. Write the eval report template (setup, table with CIs, known limitations).</li>
<li><strong>Theory · 45m</strong> — Hypothesis testing basics; read one 'evals are noisy' paper/post. quiz: CI over items vs over seeds, paired vs unpaired. Then the Beam report's Evaluation Methodology (section 4.2.4, p. 60): one page, read all of it. It is today's method.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium (1D DP).</li>
<li><strong>Commit · 10m</strong> — evals/stats.py with tests; report template.</li>
</ul>

</details>

<details>
<summary><strong>Day 40</strong> · Rebuild + open the PR · 4h 40m · LOCAL</summary>

<ul>
<li><strong>Python · 15m</strong> — <code>argparse</code> subcommands; <code>logging.getLogger</code>. Unlocks: the runner CLI in the rebuild.</li>
<li><strong>Build · 2h 30m</strong> — Blank file: rebuild runner + pass@k + bootstrap CI from memory; review. Debug drill — Claude injects: prompt template mismatch between train and eval, few-shot examples leaking the test item, judge position bias, CI computed over the wrong unit, temperature 0 with n&gt;1. Then open your open-source PR (tests + docs + small fix) on the issue you picked Sunday.</li>
<li><strong>Theory · 45m</strong> — Read the library's CONTRIBUTING guide; quiz 10 across the week.</li>
<li><strong>Classical ML · 30m</strong> — PCA and SVD: what the components are, when to use, relation to low-rank (LoRA!).</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium (intervals).</li>
<li><strong>Commit · 10m</strong> — week6/day40_rebuild.py; PR link in README.</li>
</ul>

</details>

<details>
<summary><strong>Day 41</strong> · Eval report + application wave 1 · 4h 10m · LOCAL</summary>

<ul>
<li><strong>Python · 15m</strong> — a minimal <code>pyproject.toml</code> and <code>pip install -e .</code>; a GitHub Actions workflow file. Unlocks: publishing evals/ as a package with CI.</li>
<li><strong>Build · 2h 00m</strong> — Write the 2-page report: base / SFT / DPO / distilled on your harness + lm-eval tasks, CIs, judge agreement, cost. Publish the post-training repo with <code>evals/</code> as an installable package inside it: README with one figure at the top and a 3-command reproduce, plus a GitHub Actions workflow that runs the pass@k and bootstrap tests on every push (a green badge is the cheapest engineering signal you can buy).</li>
<li><strong>Apply · 1h 15m</strong> — Wave 1 — research engineering, with what you have (GPT, SFT, DPO, distillation, evals report): Pangram Labs (Junior MLE), Reflection AI (MTS Evaluations and MTS Data Quality, NYC secondary, no years stated; the most direct match to this repo), Egra, Lightning AI (Research Engineer), Normal Computing (AI Research Resident), Anthropic Fellows (ML Systems &amp; RL track), NYU Langone CBI (Research Engineer), Trata (RS intern — ask about post-grad timing), Maywood (AI Researcher). 2–3 tailored bullets each; tracking sheet with date/status/referral. Imperfect is fine — you will send the RL repo as an update.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium (backtracking).</li>
<li><strong>Commit · 10m</strong> — evals/REPORT.md final; tracking sheet (private); pin the post-training repo on GitHub.</li>
</ul>

</details>

<details>
<summary><strong>Day 42</strong> · Week 6 review · 2h 30m</summary>

<ul>
<li><strong>Review · 30m</strong> — Rewrite pass@k + bootstrap CI from memory.</li>
<li><strong>Review · 30m</strong> — quiz 10 across Weeks 5–6; gaps.md.</li>
<li><strong>Review · 40m</strong> — Résumé: one entry for the post-training repo with two bullets (SFT/DPO/distillation results; the evals harness), each with numbers (win-rate, CI, cost). review with 'would an ML hiring manager believe this?' Finish any wave-1 submissions left from Saturday.</li>
<li><strong>Review · 30m</strong> — 30-min mock with Claude: 'design an eval for &lt;a product task&gt;' — answer out loud, get graded.</li>
<li><strong>LeetCode · 20m</strong> — Redo one LeetCode cold.</li>
</ul>

</details>

## Week 7

**RL at toy scale — then apply**

Policy gradients to GRPO on a verifiable task, scored with the harness you just built. From 2026-11-09 the reward is hardened before the run: cheating answers the verifier must reject, and a difficulty count that sets aside questions every sample passes or every sample fails. There is no value-function build: Beam's RL and nanochat's both train without one. The heavy run is rented; the smoke tests are local. Saturday is application wave 2: the RL repo goes to the roles that value it, and every wave-1 application gets a two-line update.

<details>
<summary><strong>Day 43</strong> · Policy gradients from scratch · 4h 40m · LOCAL</summary>

<ul>
<li><strong>Python · 15m</strong> — generators for rollouts (<code>yield</code>); <code>torch.distributions.Categorical</code>. Unlocks: reinforce.py.</li>
<li><strong>Build · 2h 30m</strong> — Implement REINFORCE on a bandit and on CartPole (torch, no libraries): advantage baseline, entropy bonus. Derive the PPO clipped objective on paper; implement the clipped ratio loss on a toy. teach GRPO: group-relative advantages, why no critic.</li>
<li><strong>Theory · 45m</strong> — DeepSeekMath (GRPO) §4 + Lilian Weng's RLHF post. quiz: KL penalty placement, advantage normalization, reward vs return.</li>
<li><strong>Classical ML · 30m</strong> — k-means and GMM/EM: objective, initialization, failure modes.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium (2D DP).</li>
<li><strong>Commit · 10m</strong> — week7/reinforce.py + ppo_toy.py.</li>
</ul>

</details>

<details>
<summary><strong>Day 44</strong> · A verifiable-reward environment · 4h 25m · LOCAL</summary>

<ul>
<li><strong>Python · 15m</strong> — <code>re</code> with named groups for answer extraction. Unlocks: the verifier.</li>
<li><strong>Build · 2h 45m</strong> — Write an environment for GSM8K-style math (or Countdown): prompt format, answer extraction, a unit-tested verifier, reward = format + correctness. Rollout generation through vLLM with group sampling (G=8). Measure base-model reward and format rate before any training. Two additions from 2026-11-09. (1) Write three cheating answers by hand (for example: several different final answers, the right number inside the reasoning but a wrong final answer, the right format with no number) and add a test that the verifier rejects each one. The verifier reads the final answer only, after the reasoning block. (2) Difficulty count: with 8 samples per question, count the questions where all 8 pass or all 8 fail. A group with identical rewards gives the update nothing to prefer, so set those aside and train on the mixed ones. Report the three counts (all pass / mixed / all fail).</li>
<li><strong>Theory · 45m</strong> — Reward hacking (Lilian Weng) + RLVR sections of Tülu 3. quiz: what a model can game in your reward, and how you'd detect it. Then the Beam report pp. 30–33 (sections 4.1.2 and 4.1.3): read the reward-integrity paragraphs and the task quality and difficulty rules, skim the rest.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium (greedy).</li>
<li><strong>Commit · 10m</strong> — week7/env.py with verifier tests.</li>
</ul>

</details>

<details>
<summary><strong>Day 45</strong> · GRPO run · 4h 40m · RENT ~2–3 GPU-h · ~$6–12 (old estimate)</summary>

<ul>
<li><strong>Python · 15m</strong> — <code>try</code>/<code>except</code>/<code>finally</code> with cleanup; <code>atexit</code> for run logs. Unlocks: a GRPO run you can kill safely.</li>
<li><strong>Build · 2h 30m</strong> — plan mode: write the run plan (steps, G, beta, LR, what 'learning' looks like by step 100). 15-min local smoke test at G=4 with a 256-token cap. Then rent an H100/A100: GRPO on Qwen3-0.6B with reasoning on and a fixed completion cap that you record; 200–400 steps; log reward, KL, format rate, and reasoning length and answer length as two separate curves (Beam reports the two separately, report p. 31). Reasoning makes completions longer than the old plan assumed, so re-estimate the rental from the smoke test before launching. Kill it if reward is flat after the first eval; fix and relaunch.</li>
<li><strong>Theory · 45m</strong> — quiz on GRPO hyperparameters (group size, beta, clip range, LR) and what each curve shape means.</li>
<li><strong>Classical ML · 30m</strong> — Bootstrap and a paired test, applied to your own RL eval numbers.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium (bit manipulation or math).</li>
<li><strong>Commit · 10m</strong> — week7/grpo.py + run log + W&amp;B link.</li>
</ul>

</details>

<details>
<summary><strong>Day 46</strong> · Score it properly + one ablation · 4h 25m · RENT ~1–2 GPU-h · ~$3–6</summary>

<ul>
<li><strong>Python · 15m</strong> — pandas basics: <code>read_csv</code>, <code>groupby().agg</code>, <code>pivot</code>. Unlocks: the FINDINGS table.</li>
<li><strong>Build · 2h 45m</strong> — Evaluate GRPO vs distilled vs DPO vs SFT with your harness on held-out GSM8K and one out-of-distribution task; look for length inflation (reasoning and answer separately) and format gaming; paired CIs. Run one rented ablation (no KL, G=4 vs 16, or a length penalty on reasoning tokens, which Beam uses, report p. 31). Write findings: what improved, what broke, what you'd test next.</li>
<li><strong>Theory · 45m</strong> — Read one recent RL-for-LLM paper (DAPO or Tülu 3) with structured notes: problem → method → evidence → your next test.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium (tries).</li>
<li><strong>Commit · 10m</strong> — week7/FINDINGS.md with the table.</li>
</ul>

</details>

<details>
<summary><strong>Day 47</strong> · Rebuild: distillation loss, GRPO, PPO from memory · 4h 40m · LOCAL</summary>

<ul>
<li><strong>Python · 15m</strong> — a <code>Protocol</code> class for rewards (duck typing made explicit). Unlocks: the rebuilt verifier and reward.</li>
<li><strong>Build · 2h 30m</strong> — From memory: distillation loss, GRPO advantages + loss, PPO clip; rebuild the verifier and reward. Then diff your GRPO loop against nanochat's chat_rl.py (RL on GSM8K in about 330 lines) and write down each difference. Debug drill — Claude injects: reward leakage through format, KL collapse, all-zero advantages in a group, wrong answer-tag tokenization, length explosion, reference model accidentally trainable, reward computed on the reasoning text instead of the final answer.</li>
<li><strong>Theory · 45m</strong> — quiz 10 across the week.</li>
<li><strong>Classical ML · 30m</strong> — Classical ML question bank: 24 rapid questions (regression, trees, clustering, PCA, metrics, class imbalance, cross-validation, leakage, distribution shift). The last four moved here from the old Day 24 bank.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — week7/day47_rebuild.py; debug-patterns update.</li>
</ul>

</details>

<details>
<summary><strong>Day 48</strong> · Application wave 2 — add the RL repo · 3h 40m</summary>

<ul>
<li><strong>Apply · 2h 00m</strong> — Submit the roles that benefit from the GRPO/RL artifact: Jump Trading (Campus AI RE — Deep Learning), Jane Street (MLR New Grad), Prime Intellect, Captions/Mirage, Hume AI, Cohere MTS MLE (stretches). Send a two-line update with the RL repo link to every wave-1 application that allows it. Tracking sheet.</li>
<li><strong>Build · 1h 00m</strong> — 45-min mock research interview with Claude: 'walk me through your GRPO run; what broke; what would you test next' — then fix the two weakest answers in FINDINGS.md.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — Tracking sheet (private). Pin the post-training repo; the agent repo joins it after Week 8.</li>
</ul>

</details>

<details>
<summary><strong>Day 49</strong> · Week 7 review · 2h 20m</summary>

<ul>
<li><strong>Review · 30m</strong> — Rewrite causal attention with rotary positions + a KV cache from memory (retention check).</li>
<li><strong>Review · 30m</strong> — quiz 15 across Weeks 5–7; gaps.md.</li>
<li><strong>Review · 30m</strong> — Schedule one human mock interview (friend, alum, or a paid mock) for Week 9.</li>
<li><strong>Review · 30m</strong> — Re-check the job list for new postings; note deadlines.</li>
<li><strong>LeetCode · 20m</strong> — Redo one LeetCode cold.</li>
</ul>

</details>

## Week 8

**Agent harness, eval-first**

One agent and the harness around it (the program that runs the loop, calls tools and decides what stays in context): tools in a sandbox, context that survives a long task, and a task set with hidden tests that works as the eval and as an RL environment. Then a deployed service with telemetry. Reuses Weeks 6 and 7. Revised 2026-11-09: this week serves both lanes, since agents were named in 56% of the research-titled and 71% of the applied-titled postings checked that day. Application wave 3 (applied backup) on Saturday. This is the second and last flagship repo, <code>agent</code>.

<details>
<summary><strong>Day 50</strong> · The harness: loop, tools, sandbox · 4h 40m · LOCAL</summary>

<ul>
<li><strong>Python · 15m</strong> — <code>pydantic.BaseModel</code> and <code>model_json_schema()</code>; <code>typing.Literal</code>. Unlocks: tool schemas.</li>
<li><strong>Build · 2h 30m</strong> — Tool calling with JSON-schema function definitions, structured outputs (pydantic), a bounded ReAct-style loop with max steps and retries, traces to jsonl (or Langfuse). Three tools from 2026-11-09: a code tool that runs in a sandbox (today a subprocess with its own working directory and a timeout; Day 53 moves it into a container with no network), a file tool (list, read and write, only inside that working directory), and retrieval over your own docs (a stub today; Day 51 fills it in). Log every step. Two tests: a script that sleeps forever is killed at the timeout, and the file tool refuses a path outside the working directory.</li>
<li><strong>Theory · 45m</strong> — Anthropic engineering posts: 'Effective harnesses for long-running agents' and 'Effective context engineering for AI agents'. They replace the 2024 'Building effective agents', which is still worth a skim. quiz: when not to use an agent, and what the harness decides that the model does not.</li>
<li><strong>Classical ML · 30m</strong> — Metrics recap: precision/recall, PR-AUC vs ROC-AUC, calibration — as applied to tool-call correctness.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — agent/core.py + traces/.</li>
</ul>

</details>

<details>
<summary><strong>Day 51</strong> · Retrieval you can measure + context that survives a long task · 4h 55m · LOCAL</summary>

<ul>
<li><strong>Python · 15m</strong> — <code>async def</code> / <code>await</code> / <code>asyncio.gather</code> for batched API calls. Unlocks: retrieval and judge calls without waiting in line.</li>
<li><strong>Build · 1h 15m</strong> — Retrieval, half a day from 2026-11-09. One chunking choice, local embeddings (bge/e5 via sentence-transformers) and BM25. Write a 40-question labeled set and measure recall@k for dense, BM25 and hybrid. Pick by numbers, not vibes. The reranker and the chunking comparison are cut: retrieval is one tool here, and it was named in 5% of the research-titled and 19% of the applied-titled postings.</li>
<li><strong>Build · 1h 30m</strong> — Context compaction (new 2026-11-09): what the harness does when a long task overflows the context window. Set a small budget on purpose (for example 4k tokens) and write 10 tasks long enough to pass it. Implement two policies for when the budget is passed: drop the oldest tool results, or replace them with a short summary. Measure task success and tokens used under three settings: no policy, drop, summarize. Beam's eval harness uses what its report calls a discard-all style of context compaction (p. 79).</li>
<li><strong>Theory · 45m</strong> — 'Lost in the Middle' + Anthropic's 'The components of agent memory'. quiz: what to keep, what to summarize and what to drop when the context fills; when chunk size hurts retrieval.</li>
<li><strong>Classical ML · 30m</strong> — SQL drill I: joins, group-by, having, on a toy traces schema (request, tool_call, result). Nearly every applied and forward-deployed posting lists SQL; the plan had one drill, now it has two.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — agent/retrieval.py + agent/context.py + retrieval_eval.md.</li>
</ul>

</details>

<details>
<summary><strong>Day 52</strong> · A task set with hidden tests + three measured improvements · 4h 40m · LOCAL</summary>

<ul>
<li><strong>Python · 15m</strong> — <code>contextlib.contextmanager</code> for timing and cost spans. Unlocks: eval telemetry.</li>
<li><strong>Build · 2h 30m</strong> — Build the task set as an RL environment (new 2026-11-09). Each task has the six parts Beam uses (report p. 28): a clear instruction, a workspace, a setup procedure, an initial-state check, a hidden final test the agent never sees, and a reference solution. Keep a task only if it fails when nothing is done and passes once the reference solution is applied. Write 10 by hand, then generate more with the Day 30 loop (generate, validate both ways, accept / repair / discard) until you have about 50; use your Day 39 power calculation to see what difference 50 tasks can detect. Then use your Week 6 harness on whole runs: task success by the hidden test, tool-error rate, cost, latency, with CIs. Add one integrity check on passing runs: the test files are unchanged, and your Day 38 judge reads a sample of passing traces for cheating. Make three changes (prompting, context policy, guardrails) and measure each in isolation. Add input validation and a tool allowlist. If the day runs over, the three changes finish on Day 54 after the rebuild.</li>
<li><strong>Theory · 45m</strong> — Anthropic's 'Demystifying evals for AI agents', then how Beam builds and filters agent tasks (report p. 28, Terminal Use, and p. 33, section 4.1.3: read both). Then agent benchmarks (Terminal-Bench, SWE-bench, tau-bench style): what they measure and what they miss.</li>
<li><strong>Classical ML · 30m</strong> — Probability problem set (10 problems, timed).</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — agent/tasks/ (hidden tests kept outside the agent's workspace) + agent/EVAL.md with before/after table.</li>
</ul>

</details>

<details>
<summary><strong>Day 53</strong> · Productionize · 4h 25m · LOCAL</summary>

<ul>
<li><strong>Python · 15m</strong> — <code>os.environ</code> and a <code>.env</code> file; Dockerfile basics (FROM, COPY, RUN, CMD). Unlocks: deploy.</li>
<li><strong>Build · 2h 45m</strong> — FastAPI service + Docker; deploy to a cheap host (Fly.io/Render/free tier); Postgres for traces (Neon or Supabase free tier, so the résumé can say Postgres truthfully); a tiny telemetry page (cost and latency per request, error rate; write it in TypeScript if the applied lane matters to you, since 48% of the applied-titled postings checked on 2026-11-09 name it). Move the code tool into the container with no network, which finishes the Day 50 sandbox. README with an architecture diagram and a 60-second demo GIF. CI: GitHub Actions runs the tests and builds the Docker image on every push.</li>
<li><strong>Theory · 45m</strong> — teach ML system design at intern level: serving, caching, rate limits, retries, observability, rollbacks. Vocabulary + one whiteboard pass.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — Deployed URL in README; secrets out of the repo.</li>
</ul>

</details>

<details>
<summary><strong>Day 54</strong> · Rebuild + SQL drill · 4h 40m · LOCAL</summary>

<ul>
<li><strong>Python · 15m</strong> — parametrized SQL from Python (<code>psycopg</code>), never string formatting. Unlocks: the traces table.</li>
<li><strong>Build · 2h 30m</strong> — Rebuild the agent loop, the context policy and one task with its hidden test from memory; review. Debug drill — Claude injects: tool-schema drift, runaway loop, context overflow, stale index, judge contamination, a silent retry storm, a test file the agent can see and edit.</li>
<li><strong>Theory · 45m</strong> — quiz 10 across the week.</li>
<li><strong>Classical ML · 30m</strong> — SQL drill II: window functions, CTEs, and three real queries over your own Postgres traces table (p95 latency per tool, cost per day, error rate per prompt version).</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — agent/day54_rebuild.py.</li>
</ul>

</details>

<details>
<summary><strong>Day 55</strong> · Application wave 3 — applied backup · 3h 40m</summary>

<ul>
<li><strong>Apply · 2h 00m</strong> — Submit: Clay (SWE, Applied AI), SoFi (Associate AI Engineer), Sierra (SWE, Agent), Translucent (FDIE), Palantir (Forward Deployed AI Engineer + Year at Palantir FDSE), HappyRobot (FDE, new grads OK), Northslope (FDSE), NielsenIQ (Forward Deployed AI Engineer), Cognition (Deployed Engineer, NYC secondary), Traba (SWE AI Agents / New Grad), Point72 (NLP/AI Engineer), D. E. Shaw (ML Researcher), Two Sigma (QR: ML) if the math feels ready. Demo link in every application. Forward-deployed roles are the most common accessible startup door in NYC right now; treat them as a third lane behind research engineer and applied LLM engineer.</li>
<li><strong>Build · 1h 00m</strong> — 30-min mock: 'design an agent for &lt;customer task&gt;' + 15 min on failure handling. Grade and fix.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — Tracking sheet update.</li>
</ul>

</details>

<details>
<summary><strong>Day 56</strong> · Week 8 review · 2h 20m</summary>

<ul>
<li><strong>Review · 30m</strong> — Rewrite pass@k, bootstrap CI and the distillation loss from memory (retention).</li>
<li><strong>Review · 30m</strong> — quiz 15 across Weeks 5–8; gaps.md.</li>
<li><strong>Review · 30m</strong> — Check the PR: respond to review comments.</li>
<li><strong>Review · 30m</strong> — Re-read the Day 32 anchor paper's appendix; list the seeds and configs Week 9 must add so the Day 46 comparison matches it.</li>
<li><strong>LeetCode · 20m</strong> — Redo one LeetCode cold.</li>
</ul>

</details>

## Week 9

**Seeds and the reproduction write-up**

Week 9 does not start a new project. It adds seeds to the Day 46 comparison (SFT / DPO / distilled / GRPO; if the 10 GPU-hour budget is tight, seed the GRPO arm first, since it is the anchor), matched to the anchor paper picked on Day 32, and writes it up honestly inside the post-training repo. The two pipeline-building days this saves go to the open-source PR and a mock loop. Interview loops may be running now; the daily load drops if they are.

<details>
<summary><strong>Day 57</strong> · Match the anchor · 4h 10m · LOCAL</summary>

<ul>
<li><strong>Python · 15m</strong> — <code>csv.DictWriter</code>; <code>matplotlib</code> error bars. Unlocks: the plotting script.</li>
<li><strong>Build · 2h 30m</strong> — Write <code>repro/PLAN.md</code> inside the post-training repo: the anchor paper's number, your Day 46 number, every hyperparameter that differs, the seeds you will add, compute budget (≤10 GPU-hours total), metric with CI, and the exact table you will fill. <code>critique</code> the plan as a skeptical reviewer. If no clean published number exists at this model size, say so in PLAN.md: Week 9 is then seeds plus write-up, and the report never uses the word 'replicated'.</li>
<li><strong>Theory · 45m</strong> — Ablation methodology refresher (nanoGPT speedrun notes / Chinchilla summary): fixed tokens not epochs, seeds, confounds.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — PLAN.md.</li>
</ul>

</details>

<details>
<summary><strong>Day 58</strong> · Seed sweep + PR time · 4h 25m · RENT ~6–8 GPU-h · ~$12–24</summary>

<ul>
<li><strong>Python · 15m</strong> — <code>concurrent.futures.ThreadPoolExecutor</code> for parallel eval jobs. Unlocks: scoring the sweep quickly.</li>
<li><strong>Build · 2h 45m</strong> — No refactor: the Day 46 script already takes configs. 15-min local smoke on the smallest config, then launch the rented seed sweep overnight (the Day 46 configs × 2 extra seeds). While it runs: 90 minutes on the open-source PR (respond to review, add the test a maintainer asked for), then write the plotting script (curves overlaid, final-metric bars with CIs).</li>
<li><strong>Theory · 45m</strong> — Read the original paper's appendix: hyperparameters and evaluation details you must match.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — <code>repro/sweep.sh</code>, <code>repro/plot.py</code>; PR update pushed.</li>
</ul>

</details>

<details>
<summary><strong>Day 59</strong> · Analyze · 4h 10m · RENT ~2 GPU-h · ~$4–8</summary>

<ul>
<li><strong>Python · 15m</strong> — <code>scipy.stats</code> paired test; <code>np.random.default_rng(seed)</code>. Unlocks: the CI table.</li>
<li><strong>Build · 2h 30m</strong> — Tables with CIs; did it replicate? One extra seed on the two closest configs (rented). Write 'where it didn't replicate and why' honestly — that section is what interviewers probe.</li>
<li><strong>Theory · 45m</strong> — quiz: real effect vs noise with 2 seeds; what confounds your comparison.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — results.csv + figures.</li>
</ul>

</details>

<details>
<summary><strong>Day 60</strong> · The 4-page report · 4h 25m · LOCAL</summary>

<ul>
<li><strong>Python · 15m</strong> — f-string tables in Markdown; calling pandoc from Python. Unlocks: REPORT.md to PDF.</li>
<li><strong>Build · 2h 45m</strong> — REPORT.md → PDF: setup, table, two figures, 3–5 findings, limitations, 'with 10× compute I would…'. README: one figure at the top, reproduce in 3 commands. review with 'hiring manager skimming for 60 seconds'.</li>
<li><strong>Theory · 45m</strong> — How to present a reproduction in an interview: claim → evidence → caveat → next experiment.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — Final report + repo pinned.</li>
</ul>

</details>

<details>
<summary><strong>Day 61</strong> · Retention rebuild + timed drills · 3h 55m · LOCAL</summary>

<ul>
<li><strong>Build · 2h 30m</strong> — Cold: GPT with the Day 20 parts (RMSNorm, rotary positions, KV cache) + minimal training loop (compare time to Day 26). Timed drills, 20 min each: causal attention with rotary positions, top-k / top-p / temperature sampling, LoRA layer. Debug drill round on the reproduction code.</li>
<li><strong>Theory · 45m</strong> — quiz 10.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — week9/day61_rebuild.py; drill times in notes/drills.md.</li>
</ul>

</details>

<details>
<summary><strong>Day 62</strong> · Project interview + application wave 3 · 3h 10m</summary>

<ul>
<li><strong>Build · 1h 15m</strong> — 45-min grill on the reproduction (Claude as interviewer): design choices, what surprised you, methodology flaws. Fix the weakest answers in the report.</li>
<li><strong>Apply · 1h 15m</strong> — Re-check the job list; apply to anything new (Capital One 2027 TDP/MLDP, Bloomberg 2027, Two Sigma/Jane Street off-cycle reqs typically appear now). Update résumé/LinkedIn with the reproduction.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — Tracking sheet.</li>
</ul>

</details>

<details>
<summary><strong>Day 63</strong> · Week 9 review · 2h 20m</summary>

<ul>
<li><strong>Review · 30m</strong> — quiz 15 across Weeks 5–9.</li>
<li><strong>Review · 30m</strong> — Rewrite the GRPO advantage computation and the verifier from memory.</li>
<li><strong>Review · 30m</strong> — PR status; respond or open a second small one.</li>
<li><strong>Review · 30m</strong> — Plan Week 10; move any slipped Week 5–9 item into it explicitly. Week 11 is a buffer and interview week, not a new project: list what goes there in load-bearing order (5 → 6 → 7 → 8 → 9).</li>
<li><strong>LeetCode · 20m</strong> — Redo one LeetCode cold.</li>
</ul>

</details>

## Week 10

**Systems-lite, drills, PR**

Enough systems depth to answer the questions people actually ask: profile your own loop, quantize and benchmark serving, and run one real multi-GPU job for an afternoon. Timed drills become the daily warm-up.

<details>
<summary><strong>Day 64</strong> · torch.profiler on your SFT loop · 4h 55m · LOCAL</summary>

<ul>
<li><strong>Python · 15m</strong> — the <code>torch.profiler</code> context; <code>sorted(events, key=)</code>. Unlocks: reading the trace.</li>
<li><strong>Build · 2h 30m</strong> — Profile the Week 5 SFT loop: trace, top-3 bottlenecks (dataloader, padding/packing, small kernels, host–device syncs). Fix two; measure tokens/sec and GPU utilization before/after. Write the numbers down.</li>
<li><strong>Build · 45m</strong> — Optional, systems-flavored roles only (Lightning, Modal, Jump): one fused softmax kernel in Triton, checked against <code>torch.softmax</code> on random inputs. Skip without guilt if anything from Weeks 5–9 is unfinished.</li>
<li><strong>Theory · 45m</strong> — Roofline, memory-bound vs compute-bound, arithmetic intensity. quiz: why batch size changes utilization.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — week10/profile.md with before/after.</li>
</ul>

</details>

<details>
<summary><strong>Day 65</strong> · Quantization and serving depth · 4h 25m · LOCAL</summary>

<ul>
<li><strong>Python · 15m</strong> — <code>torch.cuda.memory_allocated</code> helpers; bytes to GB conversions. Unlocks: KV-cache memory math.</li>
<li><strong>Build · 2h 45m</strong> — AWQ- or GPTQ-quantize your 1.7B model (~30 min local); benchmark vLLM throughput/latency at bf16 vs 4-bit across batch sizes; KV-cache memory math for a given context length and batch, with your own Day 20 cache as the picture. Work out what sharing key/value heads saves: Qwen3-0.6B pairs 16 query heads with 8 key/value heads, and Beam pairs 48 with 8 (report p. 6), a cache 6 times smaller than 48 key/value heads would need. Read about speculative decoding and explain it back.</li>
<li><strong>Theory · 45m</strong> — Inference math: per-token FLOPs, KV-cache bytes, when decode is bandwidth-bound. quiz.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — week10/serving_bench.md.</li>
</ul>

</details>

<details>
<summary><strong>Day 66</strong> · Multi-GPU afternoon · 4h 10m · RENT 2×A100 ~3 GPU-h · ~$8–15</summary>

<ul>
<li><strong>Python · 15m</strong> — <code>torch.distributed</code> env vars (RANK, WORLD_SIZE) and the <code>torchrun</code> CLI. Unlocks: DDP and FSDP.</li>
<li><strong>Build · 2h 30m</strong> — Rent a 2-GPU box: run the Week 5 SFT job with DDP, then FSDP; record memory and step time for each; deliberately break it (wrong world size, uneven shards, a CPU-only tensor) and fix. notes/distributed.md: what each actually shards and when you'd use which.</li>
<li><strong>Theory · 45m</strong> — Data/tensor/pipeline parallelism overview; ZeRO stages. quiz.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — week10/ddp_fsdp.py + notes.</li>
</ul>

</details>

<details>
<summary><strong>Day 67</strong> · PR push + drills · 4h 25m · LOCAL</summary>

<ul>
<li><strong>Python · 15m</strong> — git for PRs: <code>git fetch upstream</code>, rebase without the interactive flag, force-with-lease. Unlocks: pushing the PR over the line.</li>
<li><strong>Build · 2h 45m</strong> — Push the PR over the line: tests, docs, respond to review; if it is stalled, open a second small one in a different repo. Then timed drills (30 min total): KV cache and top-k / top-p sampling from memory.</li>
<li><strong>Theory · 45m</strong> — Code-review etiquette; read two merged PRs in the repo to learn the house style.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — PR links in README.</li>
</ul>

</details>

<details>
<summary><strong>Day 68</strong> · Drill day · 3h 55m · LOCAL</summary>

<ul>
<li><strong>Build · 2h 30m</strong> — Six timed drills × 20 min (set revised 2026-11-09): causal attention with rotary positions, RMSNorm, AdamW step, distillation loss, GRPO advantages, MoE forward (router, top-2, load ratio). LoRA keeps its recalls on Days 61, 70 and 82. Record times; anything over 20 min is a gap.</li>
<li><strong>Theory · 45m</strong> — quiz 10 on training craft and inference.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — notes/drills.md.</li>
</ul>

</details>

<details>
<summary><strong>Day 69</strong> · Mock loop · 3h 25m · LOCAL</summary>

<ul>
<li><strong>Build · 2h 45m</strong> — Three 45-min mocks with Claude: (1) ML-flavored coding (implement sampling with a KV cache), (2) fundamentals deep-dive (post-training/RL), (3) 'design an eval / an RL environment for X'. Grade each; write the three weakest answers into gaps.md and fix them.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — notes/mock-loop-1.md.</li>
</ul>

</details>

<details>
<summary><strong>Day 70</strong> · Week 10 review · 2h 20m</summary>

<ul>
<li><strong>Review · 30m</strong> — quiz 15.</li>
<li><strong>Review · 30m</strong> — Rewrite the LoRA layer and the distillation loss from memory.</li>
<li><strong>Review · 30m</strong> — Job list re-check; follow up on applications older than 2 weeks.</li>
<li><strong>Review · 30m</strong> — List Week 11's slippage items in load-bearing order (5 → 6 → 7 → 8 → 9); queue any re-runs they need.</li>
<li><strong>LeetCode · 20m</strong> — Redo one LeetCode cold.</li>
</ul>

</details>

## Week 11

**Buffer, second PR, mock loop 2**

The depth project (interpretability / tool-use RL / synthetic data) was dropped on 2026-09-01: a fourth artifact is worth less than a finished second one, and a reviewer who did not open your first two repos will not open the fourth. This week absorbs slippage from Weeks 5–9 first, lands the second open-source PR, and runs the second mock loop. Drills and LeetCode continue daily. Only if nothing slipped and both PRs are merged, pick one of three for Days 71–74 (list revised 2026-11-09, because the tool-use environment is now built in Week 8): (a) run GRPO on the Week 8 task set with the 1.7B model; (b) on-policy distillation, which is Beam's version: the student writes its own text and the teacher scores it (report pp. 60–62); (c) the refusal direction project (interpretability reproduction scored with your own harness; its page is written for Qwen2.5-1.5B-Instruct and has not been re-checked on Qwen3-1.7B). Pick one.

<details>
<summary><strong>Day 71</strong> · Slippage day I · 4h 10m · LOCAL</summary>

<ul>
<li><strong>Build · 2h 45m</strong> — Finish the highest-priority unfinished item from Weeks 5–9 (order 5 → 6 → 7 → 8 → 9). If nothing is unfinished: extend the evals harness with one new task type (IFEval-style constraint checking) and add it to the report, or port one of your tasks to Inspect, the open-source eval framework that Beam's report uses for its agent safety evals (pp. 100, 104).</li>
<li><strong>Theory · 45m</strong> — <code>quiz</code> on anything missed twice in gaps.md.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — Commit.</li>
</ul>

</details>

<details>
<summary><strong>Day 72</strong> · Slippage day II · 4h 10m · LOCAL</summary>

<ul>
<li><strong>Build · 2h 45m</strong> — Next unfinished item, or a second seed on the weakest result in any report.</li>
<li><strong>Theory · 45m</strong> — Two papers this week, structured notes (problem, method, evidence, my next test).</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — Commit.</li>
</ul>

</details>

<details>
<summary><strong>Day 73</strong> · Second PR · 3h 55m · LOCAL</summary>

<ul>
<li><strong>Build · 2h 30m</strong> — Open the second open-source PR in a different repo (vLLM, verifiers, TRL, or whichever library your harness leans on hardest; check its merge rate first): tests + docs + a small fix. Then 30 min of timed drills: KV cache and top-k / top-p sampling from memory.</li>
<li><strong>Theory · 45m</strong> — Read two merged PRs in that repo for house style; write your PR description in that style.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — PR link in README.</li>
</ul>

</details>

<details>
<summary><strong>Day 74</strong> · Mock loop 2 · 3h 25m · LOCAL</summary>

<ul>
<li><strong>Build · 2h 45m</strong> — Repeat the three-mock loop with new prompts (ML coding; post-training deep-dive; 'design an eval / an RL environment for X'); compare grades to Day 69. One behavioral round: 'tell me about a result that didn't replicate'.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — notes/mock-loop-2.md.</li>
</ul>

</details>

<details>
<summary><strong>Day 75</strong> · Drill day · 3h 55m · LOCAL</summary>

<ul>
<li><strong>Build · 2h 30m</strong> — Six timed drills (same set as Day 68); compare times. Rebuild the evals runner from memory.</li>
<li><strong>Theory · 45m</strong> — quiz 10.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — notes/drills.md.</li>
</ul>

</details>

<details>
<summary><strong>Day 76</strong> · Project story + applications · 3h 25m</summary>

<ul>
<li><strong>Apply · 1h 30m</strong> — Re-check the job list; apply to new postings; send a two-line update with the second PR link to every open application that allows it.</li>
<li><strong>Build · 1h 15m</strong> — Record the 2-minute portfolio pitch; fix the weakest 30 seconds; record again.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — Tracking sheet.</li>
</ul>

</details>

<details>
<summary><strong>Day 77</strong> · Week 11 review · 2h 00m</summary>

<ul>
<li><strong>Review · 30m</strong> — quiz 15.</li>
<li><strong>Review · 30m</strong> — Retention: attention + KV cache + GRPO from memory.</li>
<li><strong>Review · 40m</strong> — Job list re-check and follow-ups.</li>
<li><strong>LeetCode · 20m</strong> — Redo one LeetCode cold.</li>
</ul>

</details>

## Week 12

**Portfolio, applications, final rebuild**

Slippage first: unfinished Week 5–9 items outrank anything new. Then the two flagship repos become a portfolio page (a full day, on purpose), and the recommender conversation starts with people who have already seen your code.

<details>
<summary><strong>Day 78</strong> · Slippage day I · 4h 10m · LOCAL</summary>

<ul>
<li><strong>Build · 2h 45m</strong> — Finish the highest-priority unfinished item from Weeks 5–9 (order: 5 → 6 → 7 → 8 → 9). If nothing is unfinished, extend the evals harness with one new task type.</li>
<li><strong>Theory · 45m</strong> — quiz on anything missed twice in gaps.md.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — Commit.</li>
</ul>

</details>

<details>
<summary><strong>Day 79</strong> · Slippage day II · 4h 10m · RENT only if needed</summary>

<ul>
<li><strong>Build · 2h 45m</strong> — Next unfinished item, or a second seed on the weakest result in any report.</li>
<li><strong>Theory · 45m</strong> — Two papers this week.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — Commit.</li>
</ul>

</details>

<details>
<summary><strong>Day 80</strong> · Portfolio page · 4h 10m · LOCAL</summary>

<ul>
<li><strong>Build · 2h 45m</strong> — One static page: the two flagship repos (post-training: SFT → DPO and distillation → GRPO scored by your own harness, with the seeded reproduction; agent: deployed, with its task set and eval table), each with one figure, three numbers, and a 'what I learned' line; links to both repos, both PRs, and the reports. Deployed agent demo embedded.</li>
<li><strong>Theory · 45m</strong> — review as a master's admissions reader: what shows research ability?</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — Portfolio live.</li>
</ul>

</details>

<details>
<summary><strong>Day 81</strong> · Research statement draft + recommenders · 4h 10m · LOCAL</summary>

<ul>
<li><strong>Build · 2h 45m</strong> — Draft a 1-page statement of research interests for Fall 2027 CS/AI master's applications, citing your artifacts. Recommenders: only people who have already seen your work (a maintainer who reviewed your PR, an interviewer, a PI). Email two of them with a link to one result and one specific question, not a request for a letter; the letter ask comes after the first offer or in November, when the work speaks for you.</li>
<li><strong>Theory · 45m</strong> — Read two target programs' application requirements; note deadlines (many are Dec–Jan).</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — statement_draft.md (private).</li>
</ul>

</details>

<details>
<summary><strong>Day 82</strong> · Final retention rebuild · 3h 55m · LOCAL</summary>

<ul>
<li><strong>Build · 2h 30m</strong> — Cold, no references: GPT with the Day 20 parts + LoRA + distillation loss + evals runner. Time it against Weeks 5–9.</li>
<li><strong>Theory · 45m</strong> — quiz 20 across Weeks 5–12.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — week12/day82_rebuild.py.</li>
</ul>

</details>

<details>
<summary><strong>Day 83</strong> · Applications and follow-ups · 3h 40m</summary>

<ul>
<li><strong>Apply · 2h 00m</strong> — Re-check the job list; apply to new postings; follow up on anything older than 2 weeks; ask for referrals where you have any contact.</li>
<li><strong>Build · 1h 00m</strong> — Mock: 'explain your portfolio in 2 minutes' — record yourself; fix.</li>
<li><strong>LeetCode · 30m</strong> — NeetCode: 1 medium.</li>
<li><strong>Commit · 10m</strong> — Tracking sheet.</li>
</ul>

</details>

<details>
<summary><strong>Day 84</strong> · Month 3 review · 2h 00m</summary>

<ul>
<li><strong>Review · 40m</strong> — Read your Day 29 code. Write notes/month3.md: what you can now build from memory, what you'd do differently.</li>
<li><strong>Review · 30m</strong> — Final gaps.md pass; anything missed twice becomes next month's Block B.</li>
<li><strong>Review · 30m</strong> — Plan the next month around interview loops, not new projects.</li>
<li><strong>LeetCode · 20m</strong> — Redo two LeetCode cold.</li>
</ul>

</details>

## Study notes

### GPU rule and rental budget

Local first, always: a 15-minute smoke test on the 4070 Super before any rental. Rent an A100/H100 (roughly $1.5–3 per GPU-hour) only for jobs that would exceed an hour locally, and only with a plan-mode write-up. Kill any run that isn't learning by its first eval.

<table><thead><tr><th>Week</th><th>Runs locally (12 GB)</th><th>Rent</th><th>Est. cost</th></tr></thead><tbody>
<tr><td>5</td><td>LoRA SFT, DPO and distillation on the 0.6B; the 0.6B full fine-tune with 8-bit Adam + checkpointing only if the smoke test says under an hour</td><td>1.7B LoRA comparison; the full fine-tune if it runs past an hour (likely at this size)</td><td>$1–3</td></tr>
<tr><td>6</td><td>vLLM serving; lm-eval on the 0.6B and the 1.7B (subsample long tasks); judge via API</td><td>—</td><td>API judge ≈ $5–10</td></tr>
<tr><td>7</td><td>REINFORCE/PPO toys; GRPO smoke test (G=4, short completions)</td><td>GRPO 200–400 steps + one ablation</td><td>$9–18</td></tr>
<tr><td>8</td><td>Everything (APIs, local embeddings)</td><td>—</td><td>API ≈ $5</td></tr>
<tr><td>9</td><td>Smoke test of the smallest config</td><td>Sweep 3 configs × 2 seeds + extra seeds (≤10 GPU-h)</td><td>$16–32</td></tr>
<tr><td>10</td><td>Profiler, quantization, serving benchmarks</td><td>2×A100 for ~3 h (DDP/FSDP)</td><td>$8–15</td></tr>
<tr><td>11</td><td>Slippage re-runs, second PR, mocks</td><td>Only re-runs</td><td>$0–10</td></tr>
<tr><td>12</td><td>—</td><td>Only re-runs</td><td>$0–5</td></tr>
</tbody></table>

The dollar figures were estimated on 2026-09-01 for Qwen2.5-0.5B and 1.5B. Since 2026-11-09 the plan uses Qwen3-0.6B (751,632,384 parameters, about 1.5 times the old 0.5B) and Qwen3-1.7B, and reasoning makes Week 7 completions longer. Expect Weeks 5, 7 and 9 to cost more than shown, and re-estimate from the Day 31 and Day 45 smoke tests before renting.

### Timed drill set (from Week 9, twice a week; 20 minutes each; revised 2026-11-09)

<ul><li>Causal self-attention with rotary positions</li><li>RMSNorm forward + backward</li><li>One AdamW step with decoupled weight decay</li><li>Top-k / top-p / temperature sampling with a KV cache</li><li>LoRA linear layer with merge</li><li>Distillation loss (KL divergence) from two sets of logits</li><li>GRPO group advantages + clipped loss</li><li>Unbiased pass@k and a bootstrap CI</li><li>MoE forward: router, top-2, load ratio</li></ul>

### Reading (two per week from Week 7, structured notes: problem → method → evidence → my next test)

<ul><li>InstructGPT; LIMA; LoRA; DPO; DeepSeekMath (GRPO); Tülu 3 (RLVR); DAPO</li><li>Codex (pass@k); MT-Bench (LLM-as-judge); HELM; SWE-bench or GPQA methodology; one "evals are noisy" paper</li><li>Lilian Weng: RLHF, reward hacking, agents; Anthropic engineering: effective context engineering, effective harnesses for long-running agents, the components of agent memory, demystifying evals for AI agents; "Lost in the Middle"</li><li>Chinchilla summary and nanoGPT speedrun notes (ablation methodology); ZeRO; a vLLM/PagedAttention explainer</li><li>Reflection AI's Beam technical report (the PDF named beam-model-tech-report.pdf, 156 pages), read in pieces next to the day that builds the same thing: pp. 8–9 on Day 18, pp. 6–8 and 9–10 on Day 22, pp. 22–23 and 25–26 on Day 30, pp. 60–62 on Day 34, p. 60 on Day 39, pp. 30–33 on Day 44, pp. 28 and 33 on Day 52. Skip infrastructure, safety and the appendices for now.</li><li>Reference code to diff your own against: nanochat (gpt.py on Day 21, chat_sft.py on Day 33, chat_rl.py on Day 47); nanowhale for the mixture-of-experts layer (Day 22).</li></ul>

### Guardrails

<ul>
<li><strong>Python block first, every day (15 min).</strong> The plan assumed Python fluency you are still building; the block is where syntax stops costing build time. It teaches the construct the day's build needs, with a neutral example, before the build starts. Never skip it; never let it grow past 15 minutes.</li>
<li><strong>Plan days, not calendar days.</strong> At the 2026-09-01 pace, Wave 1 lands in late October and Day 84 around January; a Jan–Feb 2027 start is the honest target. Apply on plan day 41 whatever the calendar says; rolling roles take 3–6 weeks and fellowships (Anthropic Fellows Jan 2027, Normal residency) fit this timing.</li>
<li><strong>Two repos, finished, beat five repos, started.</strong> A reviewer opens one README and judges it the day they open it. Rebuild days rewrite the early code; that is the plan, not a problem.</li>
<li><strong>Load-bearing order when behind:</strong> Week 5 → 6 → 7 → 8 → 9. Finish a slipped item from an earlier week before starting anything new; Weeks 11 and 12 exist for this.</li>
<li><strong>Application waves are fixed dates</strong> (Days 41, 48 and 55) — ship with imperfect artifacts rather than slip them; wave 1 goes out with the evals report, the GRPO results follow as an update to the same repo. Rolling roles take 3–6 weeks.</li>
<li><strong>Predict before running</strong>: expected eval delta, loss after step 1, whether the change helps. Write it down; being wrong is the point.</li>
<li><strong>Rebuild days are non-negotiable</strong> (33, 40, 47, 54, 61, 68, 75, 82).</li>
<li><strong>SOLVE log</strong> still applies; more than 2 per week means slow down.</li>
<li><strong>LeetCode never below 30 minutes</strong> while Google/Palantir-style companies are on your list; never zero.</li>
<li><strong>Classical ML slot</strong> (Mon/Wed/Fri, Weeks 5–8) is cheap and shows up in screens at every non-lab company; don't cut it.</li>
<li><strong>Out loud</strong> for every quiz and mock. Interviews are verbal.</li>
<li><strong>If a day runs over</strong>, cut Block B before Block A; never cut the commit.</li>
<li><strong>Content revision 2026-11-09.</strong> After a syllabus audit against Stanford CS336, ARENA, 123 live postings, current open-model configs and Reflection AI's Beam technical report. Base models are Qwen3-0.6B and Qwen3-1.7B (text-only, with a reasoning block; the Qwen3.5 small models are image-and-text models and were ruled out). Day 30 keeps only generated examples that pass a check. Day 34 is DPO plus distillation, and every later DPO recall is now the distillation loss. Week 7 hardens the reward (cheating-answer tests, a difficulty count) and has no value-function build. Week 8 teaches the harness, a sandbox and context compaction, and its task set is built as an RL environment with hidden tests. Open-source PR targets are chosen by merge rate. No day was added or renumbered; two tasks were added (t34-5 and t51-6) and no existing task changed its id.</li>
</ul>

[Curriculum](../README.md) · [HTML checklist](weeks-5-12-post-training-track.html) · [Review the foundations](4-week-dl-plan.md)
