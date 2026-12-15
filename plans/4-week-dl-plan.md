# Weeks 1–4 · Deep learning foundations

[Curriculum](../README.md) · [HTML checklist](4-week-dl-plan.html) · [Continue to post-training](weeks-5-12-post-training-track.md)

Expand a day to see the exercises. To track progress, download the HTML checklist and open it in your browser.

[Setup](#setup) · [Week 1](#week-1) · [Week 2](#week-2) · [Week 3](#week-3) · [Week 4](#week-4) · [Coding practice](#coding-practice) · [Study notes](#study-notes)

## Setup

If you cloned this repository, the folders and tutor instructions already exist. You can skip creating them and start with the environment.

### Set up Claude Code as a tutor

Do this once before Day 1 (part of Day 1 morning).

<strong>1. Create the repo</strong>

```text
mkdir deep-learning-foundations && cd deep-learning-foundations && git init
mkdir week1 week2 week3 notes
```

<strong>2. Create <code>CLAUDE.md</code> at the repo root</strong> (Claude Code reads it every session):

```text
# Tutor rules
- I am learning PyTorch. You are a senior engineer pairing with a new hire.
- NEVER write a full solution unless I type "SOLVE". Default to hints.
- When I ask you to teach a new component: explain the idea, then show a
  minimal implementation line by line, and make me predict the next line
  before revealing it.
- When I say "review", critique my code: correctness, idioms, bugs,
  what an interviewer would flag. Do not rewrite it for me.
- When I say "quiz", ask me 5 questions on today's topic, one at a time.
  Wait for my answer before grading.
- When I say "stuck", ask me what I've tried before giving a hint.
- Prefer plain PyTorch. No Lightning, no high-level wrappers this month.
```

<strong>3. Modes you'll use every day</strong>
- <code>teach &lt;topic&gt;</code> — new material, first exposure
- <code>stuck</code> — after 20 min of real effort
- <code>review</code> — you finished something; ask for critique
- <code>quiz</code> — end of Block A or Block B
- <code>SOLVE</code> — escape hatch; log every use in <code>notes/solve-log.md</code> and rebuild that thing from scratch the next day

<strong>4. Environment</strong>
- Python 3.11+, <code>torch</code>, <code>torchvision</code>, <code>numpy</code>, <code>matplotlib</code>, <code>wandb</code> (or TensorBoard)
- GPU: Colab/Kaggle free tier is fine for weeks 1–2; week 3 transformer training benefits from a GPU but runs on CPU at small scale.

<strong>5. Commit rule:</strong> every day ends with a commit. Message describes what you can now do, not what you read.

## Week 1

**Tensors, autograd, and your first trained models**

<details>
<summary><strong>Day 1</strong> · Environment + tensors · 4h 25m</summary>

<ul>
<li><strong>Build · 2h 45m</strong> — Finish setup above. Then <code>teach tensors</code>: creation, dtype/device, indexing, broadcasting, views vs copies, <code>reshape</code> vs <code>view</code>, <code>einsum</code> basics. Do 20 tensor exercises Claude generates for you (shape manipulation, broadcasting puzzles, batched matmul). Predict output shapes before running.</li>
<li><strong>Theory · 45m</strong> — Read PyTorch tensor docs for 20 min. <code>quiz</code> on broadcasting rules and memory layout.</li>
<li><strong>LeetCode · 45m</strong> — LeetCode: 2 easy arrays/hashing (Two Sum, Contains Duplicate).</li>
<li><strong>Commit · 10m</strong> — <code>week1/day1_tensors.py</code> with exercises + your notes.</li>
</ul>

</details>

<details>
<summary><strong>Day 2</strong> · Autograd from the inside · 4h 25m</summary>

<ul>
<li><strong>Build · 2h 45m</strong> — <code>teach autograd</code>: <code>requires_grad</code>, the graph, <code>.backward()</code>, <code>.grad</code>, <code>no_grad</code>, <code>detach</code>, leaf vs non-leaf tensors. Then the key exercise: implement a tiny scalar autograd engine yourself (Karpathy micrograd style, ~100 lines: <code>Value</code> class with <code>+ * tanh exp pow</code> and <code>backward()</code>). Claude teaches the concept; you write the engine.</li>
<li><strong>Theory · 45m</strong> — Derive backprop for a 2-layer MLP on paper. Check each gradient against Claude. Write it up in <code>notes/backprop.md</code>.</li>
<li><strong>LeetCode · 45m</strong> — LeetCode: 2 easy (Valid Anagram, Best Time to Buy/Sell Stock).</li>
<li><strong>Commit · 10m</strong> — <code>week1/micrograd.py</code> with a test comparing your gradients to <code>torch.autograd</code>.</li>
</ul>

</details>

<details>
<summary><strong>Day 3</strong> · Manual training loop, no `nn.Module` · 4h 40m</summary>

<ul>
<li><strong>Python · 15m</strong> — dicts (<code>.get</code>, <code>.items()</code>) and slicing <code>[a:b]</code>, <code>[::2]</code>. Unlocks: Valid Anagram, MNIST batching, the slicing promise from Day 2.</li>
<li><strong>Build · 2h 45m</strong> — Linear regression then logistic regression on synthetic data using raw tensors: manual params, manual forward, <code>loss.backward()</code>, manual SGD update, <code>grad.zero_()</code>. Then MNIST 2-layer MLP the same way (load with torchvision, flatten, softmax cross-entropy). Target ≥95% test acc. Plot loss curve.</li>
<li><strong>Theory · 45m</strong> — <code>quiz</code> on: why zero grads, what cross-entropy is, softmax numerical stability (log-sum-exp), learning rate intuition.</li>
<li><strong>LeetCode · 45m</strong> — LeetCode: 1 easy + 1 medium (Group Anagrams).</li>
<li><strong>Commit · 10m</strong> — <code>week1/day3_manual_mlp.py</code>.</li>
</ul>

</details>

<details>
<summary><strong>Day 4</strong> · `nn.Module`, optimizers, DataLoader · 4h 40m</summary>

<ul>
<li><strong>Python · 15m</strong> — class inheritance and <code>super().__init__()</code>; <code>*args</code> and <code>**kwargs</code>. Unlocks: subclassing <code>nn.Module</code>, passing configs through.</li>
<li><strong>Build · 2h 45m</strong> — <code>teach nn.Module</code>: <code>__init__</code>/<code>forward</code>, parameters, <code>nn.Linear</code>, <code>nn.Sequential</code>, <code>state_dict</code>. Refactor yesterday's MLP into a module. Then <code>teach DataLoader</code> and <code>Dataset</code> (write a custom Dataset). Swap manual SGD for <code>torch.optim.SGD</code> then <code>Adam</code>. Add a proper train/val split and an eval function that runs under <code>no_grad</code> in <code>eval()</code> mode.</li>
<li><strong>Theory · 45m</strong> — Read about Adam (the update equations). Explain to Claude in your own words why it uses two moments; have it poke holes.</li>
<li><strong>LeetCode · 45m</strong> — LeetCode: 2 medium (Top K Frequent, Product of Array Except Self).</li>
<li><strong>Commit · 10m</strong> — <code>week1/day4_module_mlp.py</code> + <code>week1/data.py</code>.</li>
</ul>

</details>

<details>
<summary><strong>Day 5</strong> · Rebuild from memory + break things on purpose · 4h 40m</summary>

<ul>
<li><strong>Python · 15m</strong> — list comprehension; <code>enumerate</code> and <code>zip</code>. Unlocks: rebuild-day loop idioms, parameter counting in one line.</li>
<li><strong>Build · 2h 45m</strong> — Blank file. Rebuild the full MLP pipeline (Dataset, DataLoader, Module, loop, eval) from memory, no references. <code>review</code> when done. Then the diagnostic drill — Claude injects one bug at a time into a copy of your script (wrong LR by 100x, forgot <code>zero_grad</code>, forgot <code>model.train()</code>, labels shifted, loss on logits vs probabilities, shuffle=False, dtype mismatch). You diagnose from the loss curve and symptoms only. Record each in <code>notes/debug-patterns.md</code>.</li>
<li><strong>Theory · 45m</strong> — <code>quiz</code>: overfitting vs underfitting signals, train/val/test hygiene, why shuffle.</li>
<li><strong>LeetCode · 45m</strong> — LeetCode: 2 medium (Valid Sudoku, Longest Consecutive Sequence).</li>
<li><strong>Commit · 10m</strong> — <code>week1/day5_rebuild.py</code>, <code>notes/debug-patterns.md</code>.</li>
<li><strong>Recall · 10m</strong> — Tonight: the MLP pipeline skeleton from <code>week1/day5_rebuild.py</code>: the Dataset's three methods, the DataLoader line, the Module, the train loop (zero_grad, forward, loss, backward, step) and eval under <code>no_grad</code> in <code>eval()</code> mode. Goal: blank file, no looking, by Day 7.</li>
</ul>

</details>

<details>
<summary><strong>Day 6</strong> · Regularization + experiment tracking · 4h 40m</summary>

<ul>
<li><strong>Python · 15m</strong> — <code>@dataclass</code> for a config; <code>argparse</code> flags. Unlocks: the sweep table and checkpoint flags.</li>
<li><strong>Build · 2h 45m</strong> — Add to the MLP: dropout, weight decay, early stopping, LR scheduler (StepLR, then cosine). Set up W&amp;B or TensorBoard logging. Run a small sweep (3 LRs × 2 dropout values) and put a results table in the README. Add checkpoint save/load and prove a resumed run continues correctly.</li>
<li><strong>Theory · 45m</strong> — Read on bias/variance and regularization. Write a half-page in <code>notes/regularization.md</code> on when each technique helps.</li>
<li><strong>LeetCode · 45m</strong> — LeetCode: 2 medium (3Sum, Container With Most Water).</li>
<li><strong>Commit · 10m</strong> — week1 README with the sweep table.</li>
<li><strong>Recall · 10m</strong> — Tonight (catch-up for Day 7): micrograd <code>backward()</code> (topological order, then the reversed loop) and the 2-layer MLP gradients on paper. Neither has been recalled since Day 2, and Day 7 tests both cold.</li>
</ul>

</details>

<details>
<summary><strong>Day 7</strong> · Review (2–3 hrs) · 2h 50m</summary>

<ul>
<li><strong>Review · 30m</strong> — Re-derive backprop on paper, cold.</li>
<li><strong>Review · 30m</strong> — Rewrite the micrograd <code>backward()</code> from memory.</li>
<li><strong>Review · 30m</strong> — <code>quiz</code> 10 questions across the whole week. Anything you miss goes in <code>notes/gaps.md</code>.</li>
<li><strong>Review · 30m</strong> — Rebuild anything you used <code>SOLVE</code> on.</li>
<li><strong>Review · 30m</strong> — LeetCode: redo one problem from the week without looking.</li>
<li><strong>Review · 20m</strong> — Cold, timed: the full MLP pipeline from a blank file, no looking. Compare with your Day 5 misses in <code>notes/recall.md</code>. Anything still missed goes in <code>notes/gaps.md</code> and gets a recall night in week 2.</li>
</ul>

</details>

## Week 2

**CNNs, training craft, and real datasets**

<details>
<summary><strong>Day 8</strong> · Convolutions from scratch · 4h 40m</summary>

<ul>
<li><strong>Python · 15m</strong> — nested helper functions; <code>assert x.shape == (B, C, H, W)</code>; pytest basics (<code>def test_...</code>, run <code>pytest -q</code>). Unlocks: conv tests against <code>F.conv2d</code>.</li>
<li><strong>Build · 2h 45m</strong> — <code>teach conv2d</code>: kernels, stride, padding, channels, receptive field, parameter counting. Implement a naive 2D convolution in NumPy/pure PyTorch loops, then with <code>unfold</code>, and verify against <code>F.conv2d</code>. Implement max pooling the same way. Compute output shapes by hand for 5 configs before running.</li>
<li><strong>Theory · 45m</strong> — <code>quiz</code>: param count of a conv layer, why weight sharing, receptive field calc.</li>
<li><strong>LeetCode · 45m</strong> — LeetCode: 2 medium two-pointer/sliding window (Longest Substring Without Repeating, Trapping Rain Water is a stretch).</li>
<li><strong>Commit · 10m</strong> — <code>week2/conv_from_scratch.py</code> with tests.</li>
<li><strong>Recall · 10m</strong> — Tonight: naive conv2d with loops, the output-size formula <code>(H + 2P - K) // S + 1</code>, and max pooling. Check against <code>week2/conv_from_scratch.py</code>. Tested cold on Days 14 and 28.</li>
</ul>

</details>

<details>
<summary><strong>Day 9</strong> · CNN on CIFAR-10 · 4h 40m</summary>

<ul>
<li><strong>Python · 15m</strong> — generators and <code>yield</code>; <code>with</code> as a context manager and <code>@torch.no_grad()</code> as a decorator. Unlocks: data loading and the eval function.</li>
<li><strong>Build · 2h 45m</strong> — Build a small CNN (conv-bn-relu blocks, pooling, classifier head) with <code>nn.Conv2d</code> and <code>nn.BatchNorm2d</code>. Load CIFAR-10 with normalization. Train on GPU. Target ≥75% test acc in under 20 min of training. Log to W&amp;B.</li>
<li><strong>Theory · 45m</strong> — <code>teach batchnorm</code>: what it does in train vs eval, why it helps, running stats. Then compare to layer norm conceptually (you'll need this for week 3).</li>
<li><strong>LeetCode · 45m</strong> — LeetCode: 2 medium (Binary Search variants).</li>
<li><strong>Commit · 10m</strong> — <code>week2/cifar_cnn.py</code>.</li>
<li><strong>Recall · 10m</strong> — Tonight: the CIFAR CNN pipeline: a conv-bn-relu block, the normalized loader, the train/eval loop with <code>model.train()</code>/<code>model.eval()</code>, plus two sentences on batchnorm in train vs eval. Check against <code>week2/cifar_cnn.py</code>. Rebuilt cold on Day 12.</li>
</ul>

</details>

<details>
<summary><strong>Day 10</strong> · Data augmentation + reaching 85%+ · 4h 40m</summary>

<ul>
<li><strong>Python · 15m</strong> — <code>*layers</code> unpacking into <code>nn.Sequential</code>; <code>isinstance</code> checks. Unlocks: building blocks from a list.</li>
<li><strong>Build · 2h 45m</strong> — Add augmentation (random crop, flip, maybe cutout). Add cosine LR with warmup. Try a ResNet-style block with skip connections — <code>teach residual connections</code>, then implement <code>BasicBlock</code> yourself. Target ≥85% test acc. Keep a results table of each change and its effect.</li>
<li><strong>Theory · 45m</strong> — Read the ResNet paper's intro + Figure 2 only. Explain to Claude why skip connections help optimization.</li>
<li><strong>LeetCode · 45m</strong> — LeetCode: 2 medium (linked lists: Reverse, Merge Two Sorted, Reorder).</li>
<li><strong>Commit · 10m</strong> — <code>week2/cifar_resnet.py</code> + updated table.</li>
<li><strong>Recall · 10m</strong> — Tonight: <code>BasicBlock</code> with its skip connection (including the 1x1 shortcut when shapes change), the augmentation transforms, and the cosine-with-warmup schedule. Check against <code>week2/cifar_resnet.py</code>. Tested on Days 12 and 14.</li>
</ul>

</details>

<details>
<summary><strong>Day 11</strong> · Training-dynamics lab: make a deep net fail, then fix it · 4h 40m</summary>

<ul>
<li><strong>Python · 15m</strong> — iterating <code>named_parameters()</code> into a dict; a function you hand to PyTorch to call later (<code>register_forward_hook</code>). Unlocks: recording every layer's outputs without editing the model.</li>
<li><strong>Build · 2h 45m</strong> — New on 2026-11-09 (this day was transfer learning). Build a 10-layer MLP on MNIST and make it fail on purpose with a bad starting scale for the weights (try std 1.0, then std 0.001). Record three numbers per layer with a forward hook and <code>named_parameters()</code>: the spread (std) of the layer's outputs, the size of its gradient, and the size of its weights. Plot them by layer. Then fix it in three steps and re-plot after each: fan-in initialization (starting weights scaled by the number of inputs to the layer), normalization (<code>nn.BatchNorm1d</code>, then <code>nn.LayerNorm</code>), skip connections. Last, the residual-growth check: add up n independent random vectors (entries with std 1) and measure the std of the sum for n = 4, 16, 64. Predict each number before running. Keep the logging helper in its own function; Day 18 reuses it.</li>
<li><strong>Theory · 45m</strong> — <code>quiz</code>: why the spread of the outputs grows or shrinks layer by layer, what loss a 10-class model sits at when it has learned nothing, what fan-in initialization fixes, and what normalization and skip connections each add. Reference to compare your plots with: Karpathy's makemore lecture on activations, gradients and BatchNorm. The old Day 11 questions (fine-tune vs freeze, learning rates for pretrained layers, forgetting) moved to Day 31, where LoRA freezes the base weights.</li>
<li><strong>LeetCode · 45m</strong> — LeetCode: 2 medium (trees: Max Depth, Invert, Level Order).</li>
<li><strong>Commit · 10m</strong> — <code>week2/dynamics_lab.py</code> + the per-layer plots.</li>
</ul>

</details>

<details>
<summary><strong>Day 12</strong> · Rebuild from memory + debug drill 2 · 4h 25m</summary>

<ul>
<li><strong>Build · 2h 45m</strong> — Blank file: rebuild the CIFAR CNN pipeline with augmentation and scheduler from memory. <code>review</code>. Then debug drill round 2 — Claude injects harder bugs: BN in wrong mode at eval, normalization stats wrong, augmentation applied to test set, off-by-one in padding, channels-first/last confusion, gradient explosion from no clipping. Diagnose from curves and outputs only.</li>
<li><strong>Theory · 45m</strong> — Update <code>notes/debug-patterns.md</code>. <code>quiz</code> on everything CNN.</li>
<li><strong>LeetCode · 45m</strong> — LeetCode: 2 medium (trees: Validate BST, Lowest Common Ancestor).</li>
<li><strong>Commit · 10m</strong> — <code>week2/day12_rebuild.py</code>.</li>
</ul>

</details>

<details>
<summary><strong>Day 13</strong> · Embeddings + sequence data (bridge to week 3) · 4h 40m</summary>

<ul>
<li><strong>Python · 15m</strong> — string methods, <code>sorted(..., key=)</code>, set operations. Unlocks: the char vocab and tokenizer.</li>
<li><strong>Build · 2h 45m</strong> — <code>teach embeddings</code>: <code>nn.Embedding</code> as a lookup table, why not one-hot. Build a bigram character-level language model on a small text file (names dataset or any text): tokenizer (char → int), <code>nn.Embedding</code>, train/val split, sampling from the model. Then extend to an MLP LM with a context window of 3–8 chars. Measure val loss. Generate samples.</li>
<li><strong>Theory · 45m</strong> — <code>teach</code> the idea of a language model as next-token prediction and what cross-entropy means there. Understand perplexity.</li>
<li><strong>LeetCode · 45m</strong> — LeetCode: 2 medium (heap: Kth Largest, K Closest Points).</li>
<li><strong>Commit · 10m</strong> — <code>week2/char_lm_mlp.py</code>.</li>
<li><strong>Recall · 10m</strong> — Tonight (spacing for week 1): the Adam update (m, v, bias correction, step) and cross-entropy as <code>-log p</code>, on paper. Today's own material is not tested cold later; these two are, on Days 21 and 28.</li>
</ul>

</details>

<details>
<summary><strong>Day 14</strong> · Review (2–3 hrs) · 2h 30m</summary>

<ul>
<li><strong>Review · 30m</strong> — Rewrite naive conv2d from memory.</li>
<li><strong>Review · 30m</strong> — Rewrite a residual block from memory.</li>
<li><strong>Review · 30m</strong> — Explain batch norm train vs eval out loud, then get quizzed. Then explain from your Day 11 plots why the deep net failed with a bad starting scale, and which fix did what.</li>
<li><strong>Review · 30m</strong> — <code>quiz</code> 10 across week 2. Update <code>notes/gaps.md</code>.</li>
<li><strong>Review · 30m</strong> — Redo one LeetCode from the week cold.</li>
</ul>

</details>

## Week 3

**Attention and the transformer**

<details>
<summary><strong>Day 15</strong> · Self-attention from scratch · 4h 40m</summary>

<ul>
<li><strong>Python · 15m</strong> — tuple unpacking <code>B, T, C = x.shape</code>; <code>@staticmethod</code>. Unlocks: attention with explicit shapes on every line.</li>
<li><strong>Build · 2h 45m</strong> — <code>teach attention</code>: queries/keys/values, scaled dot product, softmax over keys, causal mask. Implement single-head causal self-attention on a batch of random tensors with explicit shape comments on every line <code>(B, T, C)</code>. Verify against <code>F.scaled_dot_product_attention</code>. Then do the "predict the next line" drill for the whole function a second time, closed-book.</li>
<li><strong>Theory · 45m</strong> — Read "Attention Is All You Need" sections 3.2–3.3 only. Draw the attention computation by hand for T=3.</li>
<li><strong>LeetCode · 45m</strong> — LeetCode: 2 medium (graphs: Number of Islands, Clone Graph).</li>
<li><strong>Commit · 10m</strong> — <code>week3/attention.py</code> with shape tests.</li>
<li><strong>Recall · 10m</strong> — Tonight: single-head causal self-attention with a <code>(B, T, C)</code> shape comment on every line: q/k/v, scaled scores, mask, softmax over keys, weighted sum. Check against <code>week3/attention.py</code>. Tested on Days 19, 21, 26, 28.</li>
</ul>

</details>

<details>
<summary><strong>Day 16</strong> · Multi-head attention + the transformer block · 4h 40m</summary>

<ul>
<li><strong>Python · 15m</strong> — <code>nn.ModuleList</code> inside a comprehension; a <code>.view</code> then <code>.transpose</code> chain, read left to right. Unlocks: the multi-head split.</li>
<li><strong>Build · 2h 45m</strong> — Implement multi-head attention (split heads via reshape/transpose, not a loop; then also the loop version to understand it). Add the feedforward MLP, layer norm (pre-norm), residual connections, dropout. Assemble a <code>Block</code>. <code>review</code> with focus on shapes and idioms. Count parameters by hand and verify with code.</li>
<li><strong>Theory · 45m</strong> — <code>teach layernorm vs batchnorm</code> for sequences. <code>quiz</code> on why scale by sqrt(d), why multiple heads, why pre-norm.</li>
<li><strong>LeetCode · 45m</strong> — LeetCode: 2 medium (graphs: Course Schedule, Pacific Atlantic).</li>
<li><strong>Commit · 10m</strong> — <code>week3/transformer_block.py</code>.</li>
<li><strong>Recall · 10m</strong> — Tonight: the multi-head split and merge (<code>.view</code> then <code>.transpose</code>, and back) and the Block's forward (pre-norm, two residuals). Check against <code>week3/transformer_block.py</code>. Tested on Days 19, 21, 26.</li>
</ul>

</details>

<details>
<summary><strong>Day 17</strong> · Full GPT + training on text · 4h 40m</summary>

<ul>
<li><strong>Python · 15m</strong> — <code>@torch.no_grad()</code> on <code>generate</code>; dict comprehension over a <code>state_dict</code>; <code>torch.sort</code> with <code>torch.cumsum</code>. Unlocks: sampling (top-k and top-p) and checkpoint save.</li>
<li><strong>Build · 2h 45m</strong> — Assemble: token embedding + positional embedding → N blocks → final LN → LM head. Write the <code>generate</code> method (autoregressive sampling with temperature, top-k and top-p; top-p keeps the smallest set of tokens whose probabilities add up to p, and was added on 2026-11-09). Train on tiny Shakespeare (or any ~1MB text) at small scale (e.g. 4 layers, 4 heads, 128 dim, T=64). Get val loss dropping and samples that look like English-ish text. Log to W&amp;B.</li>
<li><strong>Theory · 45m</strong> — Compare your code to nanoGPT's <code>model.py</code> line by line. Note every difference in <code>notes/gpt-diff.md</code> and ask Claude about each.</li>
<li><strong>LeetCode · 45m</strong> — LeetCode: 2 medium (1D DP: Climbing Stairs, House Robber, Coin Change).</li>
<li><strong>Commit · 10m</strong> — <code>week3/gpt.py</code>, <code>week3/train.py</code>.</li>
<li><strong>Recall · 10m</strong> — Tonight: the GPT forward (token + position embeddings, blocks, final LN, head) and <code>generate</code> (crop context, last-step logits, temperature, top-k, top-p, sample, append). Check against <code>week3/gpt.py</code>. Rebuilt cold on Days 19 and 26.</li>
</ul>

</details>

<details>
<summary><strong>Day 18</strong> · Training craft at scale · 4h 40m</summary>

<ul>
<li><strong>Python · 15m</strong> — f-string float formatting <code>{loss:.3f}</code>; <code>logging</code> basics. Unlocks: readable training log lines.</li>
<li><strong>Build · 2h 45m</strong> — Add: gradient clipping, AdamW with weight decay only on matrices, cosine schedule with warmup, mixed precision (<code>torch.autocast</code>), gradient accumulation, checkpointing/resume, eval every N steps. Log the total gradient norm and each layer's weight norm with your Day 11 helper. Scale the model up as far as your GPU allows and train for ~30 min. Run 2 ablations (e.g. no positional embedding, no layer norm) and record val loss in a table.</li>
<li><strong>Theory · 45m</strong> — <code>teach</code> why each of those training tricks exists. <code>quiz</code> on mixed precision pitfalls and gradient accumulation math. Then the Beam report's Training Recipe (section 2.1.2, pp. 8–9): read the optimizer and schedule paragraphs, skim the rest. It uses the schedule shape and the weight-decay rule you just built.</li>
<li><strong>LeetCode · 45m</strong> — LeetCode: 2 medium (DP: Longest Increasing Subsequence, Word Break).</li>
<li><strong>Commit · 10m</strong> — <code>week3/train.py</code> with flags + ablation table in README.</li>
</ul>

</details>

<details>
<summary><strong>Day 19</strong> · The big rebuild · 4h 25m</summary>

<ul>
<li><strong>Build · 2h 45m</strong> — Blank file, no references, no Claude until done: full GPT (attention, MHA, block, model, generate) plus a minimal training loop. Time yourself. Then <code>review</code>. Then debug drill 3 — Claude injects: wrong mask (future leakage), transposed K, missing scale, positional embedding shape bug, softmax on wrong dim, loss ignoring shift by one. Diagnose.</li>
<li><strong>Theory · 45m</strong> — Update <code>notes/debug-patterns.md</code>. Write <code>notes/transformer-from-memory.md</code>: explain every component in your own words, no code.</li>
<li><strong>LeetCode · 45m</strong> — LeetCode: 2 medium (2D DP or intervals).</li>
<li><strong>Commit · 10m</strong> — <code>week3/day19_rebuild.py</code>.</li>
</ul>

</details>

<details>
<summary><strong>Day 20</strong> · The current block: RMSNorm, rotary positions, KV cache + interview run · 4h 40m</summary>

<ul>
<li><strong>Python · 15m</strong> — <code>time.perf_counter()</code> timing; even and odd slices <code>x[..., 0::2]</code> and <code>x[..., 1::2]</code>; <code>torch.cat</code> along a chosen dim. Unlocks: rotating pairs of numbers, growing the cache, and timing it.</li>
<li><strong>Build · 2h 45m</strong> — All three are required (this was "pick 2 of 4" before 2026-11-09). (1) RMSNorm in place of LayerNorm: rescale a vector to a fixed size without subtracting its mean. (2) Rotary positions in place of the learned position embedding: rotate the query and key vectors inside attention by an angle that depends on position. (3) A KV cache in <code>generate</code>: each layer keeps its keys and values for earlier tokens, so a new token is one step of work. Verify each: the model still trains to a similar val loss with (1) and (2), and cached generation gives exactly the same tokens as uncached at a fixed seed, faster. The classic bug: with the cache on, the new token must be rotated by its real position, not position 0. Record val loss and tokens/sec in a table. Stretch only if time is left: grouped-query attention (several query heads share one key/value head). The old tokenizer option moved to Day 29.</li>
<li><strong>Theory · 45m</strong> — Mock interview with Claude, 45 min: "explain transformers to me," "why layer norm," "what changed between the GPT-2 block and the block current models use," "how does generation work," "what would you change to make this faster at inference." Answer out loud, then get graded.</li>
<li><strong>LeetCode · 45m</strong> — LeetCode: 1 medium + 1 hard attempt (30 min cap).</li>
<li><strong>Commit · 10m</strong> — <code>week3/gpt_modern.py</code> + the results table.</li>
<li><strong>Recall · 10m</strong> — Tonight: RMSNorm's forward, the rotary rotation of one pair of numbers by an angle, and the KV cache's one step in <code>generate</code> (append this token's keys and values, attend over the whole cache). Check against <code>week3/gpt_modern.py</code>. Rebuilt cold on Days 26, 61 and 82; the cache is also drilled on Days 49, 67, 73 and 77.</li>
</ul>

</details>

<details>
<summary><strong>Day 21</strong> · Week 3 + full review (3 hrs) · 2h 30m</summary>

<ul>
<li><strong>Review · 30m</strong> — Rewrite single-head attention and the transformer block from memory, cold.</li>
<li><strong>Review · 30m</strong> — Re-derive backprop and explain Adam, cold (week 1 retention check).</li>
<li><strong>Review · 30m</strong> — <code>quiz</code> 15 questions across all three weeks. Final update to <code>notes/gaps.md</code>.</li>
<li><strong>Review · 30m</strong> — Clean the repo: top-level README with a one-paragraph summary per week, results tables, and what you can now build from memory. This README becomes the "from-scratch depth" project on your resume.</li>
<li><strong>Review · 30m</strong> — Diff your Day 20 block against nanochat's <code>gpt.py</code> (Karpathy's current from-scratch reference: rotary positions, RMSNorm, and a KV cache in its <code>engine.py</code>). Add every difference to <code>notes/gpt-diff.md</code> under the Day 17 nanoGPT notes and ask Claude about each. Week 4 needs no planning slot; its cards are the plan.</li>
</ul>

</details>

## Week 4

**Fundamentals bank, Project 1, and first applications**

<details>
<summary><strong>Day 22</strong> · Toy mixture-of-experts + Project 1 scoping · 4h 40m</summary>

<ul>
<li><strong>Python · 15m</strong> — <code>torch.topk</code> (returns values and indices); <code>torch.bincount</code> for counting. Unlocks: the router and the expert-load count.</li>
<li><strong>Build · 1h 15m</strong> — Toy mixture-of-experts (MoE), new and required from 2026-11-09. Replace the block's one MLP with 4 smaller MLPs (experts) and a router: one linear layer that scores the 4 experts for each token, keeps the top 2, and mixes their two outputs by the normalized scores. Make each expert half as wide as the old MLP, so the work per token stays the same. Train it and print one health number as it trains: the busiest expert's share of tokens divided by an even share (1.0 is perfectly balanced; Beam ends pretraining at 1.04, report p. 8). If one expert takes nearly everything, write down what you see before fixing anything. Reference to diff against afterwards: nanowhale (<code>huggingface/nanowhale</code> on GitHub), a 110M-parameter model with 4 routed experts, 1 shared expert and top-2 routing.</li>
<li><strong>Build · 1h 30m</strong> — Scope Project 1 using your week-3 GPT: a small, honest ablation study at fixed compute. Menu from 2026-11-09, pick one or two: the GPT-2 block against the current block, one part at a time (LayerNorm vs RMSNorm, learned vs rotary positions); one MLP against the 4-expert MoE at equal work per token; AdamW against Muon (optional; nanochat's <code>optim.py</code> is a working reference). The older options still count: depth vs width, pre-norm vs post-norm, an LR sweep. Write a half-page <code>projects/p1/PLAN.md</code>: hypothesis, what you'll vary, what you'll hold fixed, the metric (val loss at N tokens), and the table you'll fill in. <code>review</code> the plan.</li>
<li><strong>Theory · 45m</strong> — Read the Beam report's Model Architecture (section 2.1.1, pp. 6–8) now that you have built its parts. In Table 1, tick every row you have implemented. Read Attention and Mixture of Experts, skim Residual Stability, skip the formulas. Then Scaling Methodology (section 2.1.3, pp. 9–10): note what "fair comparison" means there (a change counts only if it beats training-seed noise).</li>
<li><strong>LeetCode · 45m</strong> — LeetCode: 2 medium (stack: Valid Parentheses, Min Stack, Daily Temperatures).</li>
<li><strong>Commit · 10m</strong> — <code>week4/moe.py</code> + <code>projects/p1/PLAN.md</code>.</li>
<li><strong>Recall · 10m</strong> — Tonight: the MoE forward: router scores, top-2, normalized weights, weighted sum of the two experts' outputs, and the load ratio (busiest expert's share over an even share). Check against <code>week4/moe.py</code>. Rebuilt cold on Day 26 and drilled from Week 9.</li>
</ul>

</details>

<details>
<summary><strong>Day 23</strong> · Project 1: run the sweep · 4h 40m</summary>

<ul>
<li><strong>Python · 15m</strong> — <code>csv.DictWriter</code>; <code>matplotlib</code> overlaid curves with labels. Unlocks: results.csv and the sweep plots.</li>
<li><strong>Build · 2h 45m</strong> — Refactor <code>train.py</code> into a config-driven script (argparse or a dict), add a results logger that appends to <code>results.csv</code>. Launch the sweep (6–10 runs, ~10–15 min each, use Colab/Kaggle GPU). While runs go, write the plotting script: val-loss curves overlaid, plus a bar chart of final val loss per config.</li>
<li><strong>Theory · 45m</strong> — <code>quiz</code>: how to tell a real effect from noise with one seed, why you fix tokens not epochs, what confounds a depth-vs-width or a dense-vs-MoE comparison.</li>
<li><strong>LeetCode · 45m</strong> — LeetCode: 2 medium (sliding window: Longest Repeating Character Replacement, Permutation in String).</li>
<li><strong>Commit · 10m</strong> — <code>projects/p1/train.py</code>, <code>sweep.sh</code>, partial <code>results.csv</code>.</li>
</ul>

</details>

<details>
<summary><strong>Day 24</strong> · Question bank + finish experiments · 4h 25m</summary>

<ul>
<li><strong>Build · 1h 15m</strong> — Question bank (moved here from Day 22 on 2026-11-09). Have Claude run a 40-question oral drill on optimization and regularization: SGD vs Adam vs AdamW, momentum, LR schedules, weight decay vs L2, dropout, batch norm vs layer norm vs RMSNorm, vanishing/exploding gradients, initialization (your Day 11 lab). Answer out loud before typing. Log misses in <code>notes/gaps.md</code>. The old round 2 (metrics and data) now lives in the classical-ML slots on Days 47 and 50.</li>
<li><strong>Build · 1h 30m</strong> — Finish any reruns (one extra seed on the two closest configs). Generate final figures. Start <code>projects/p1/REPORT.md</code>: setup, table, figures, 3–5 bullet findings, 2 bullets on what you'd do with 10× compute.</li>
<li><strong>Theory · 45m</strong> — Re-derive backprop through a layer norm and through attention scores on paper. Check with Claude.</li>
<li><strong>LeetCode · 45m</strong> — LeetCode: 2 medium (backtracking: Subsets, Combination Sum).</li>
<li><strong>Commit · 10m</strong> — figures + draft report.</li>
</ul>

</details>

<details>
<summary><strong>Day 25</strong> · Write-up and project interview · 4h 25m</summary>

<ul>
<li><strong>Build · 1h 30m</strong> — Finish <code>REPORT.md</code> (target: readable in 5 minutes). Write the repo README: what it is, one figure at the top, how to reproduce in 3 commands. Clean dead code. <code>review</code> with the prompt "you are a hiring manager skimming this for 60 seconds; what's unclear?"</li>
<li><strong>Build · 1h 15m</strong> — Project interview, 45 min: Claude plays an interviewer and grills you on Project 1 — design choices, what surprised you, what's wrong with the methodology, what you'd change. Then 30 min fixing the weakest answers in the report.</li>
<li><strong>Theory · 45m</strong> — Watch/read one real "walk me through a project" interview example; note the structure (problem → approach → result → what you learned).</li>
<li><strong>LeetCode · 45m</strong> — LeetCode: 2 medium (backtracking: Permutations, Word Search).</li>
<li><strong>Commit · 10m</strong> — final Project 1.</li>
</ul>

</details>

<details>
<summary><strong>Day 26</strong> · Retention rebuild + resume · 4h 25m</summary>

<ul>
<li><strong>Build · 1h 30m</strong> — Cold rebuild, no references, on the Day 20 parts: attention with rotary positions + the block with RMSNorm + the generate loop with a KV cache. Time it; compare to Day 19. Then cold: the MoE forward (router, top-2, weighted sum) and a manual training loop. Anything slower or wrong than before goes in <code>notes/gaps.md</code>.</li>
<li><strong>Build · 1h 15m</strong> — Resume: add Project 1 and the foundations repo as two entries with result-oriented bullets (numbers, not adjectives). <code>review</code> each bullet with "would an ML hiring manager believe this?" Update LinkedIn/GitHub profile to match.</li>
<li><strong>Theory · 45m</strong> — <code>teach</code> ML system design at intern level: training vs serving, batch vs online features, where latency comes from, what you monitor. Just the vocabulary today.</li>
<li><strong>LeetCode · 45m</strong> — LeetCode: timed mock — 1 medium in 25 min, then review.</li>
<li><strong>Commit · 10m</strong> — <code>week4/day26_rebuild.py</code>, resume PDF in a private folder (not the repo).</li>
</ul>

</details>

<details>
<summary><strong>Day 27</strong> · Apply + set up week 5 · 4h 25m</summary>

<ul>
<li><strong>Build · 1h 30m</strong> — Applications: 15 ML/AI engineering internships or new-grad roles. Use Claude to tailor 2–3 bullets per posting, not the whole resume. Track in a sheet: company, role, date, referral?, status.</li>
<li><strong>Build · 1h 15m</strong> — Week 5 prep: install <code>transformers</code>, <code>datasets</code>, <code>peft</code>, <code>accelerate</code>. Run a pretrained model end to end (load, tokenize, generate). Fine-tune nothing yet; just confirm the pipeline works and read the <code>AutoModel</code> / <code>Trainer</code> docs for 30 min. Create the <code>post-training</code> repo now (sft/, dpo/, distill/, grpo/, evals/, repro/); Weeks 5, 6, 7 and 9 all land there.</li>
<li><strong>Theory · 45m</strong> — Mock interview, 30 min: 10 rapid-fire fundamentals questions + "explain your project in 2 minutes." Grade.</li>
<li><strong>LeetCode · 45m</strong> — LeetCode: 2 medium (intervals: Merge Intervals, Non-overlapping Intervals).</li>
<li><strong>Commit · 10m</strong> — <code>week5/smoke_test.py</code>.</li>
</ul>

</details>

<details>
<summary><strong>Day 28</strong> · Month 1 review (3 hrs) · 3h</summary>

<ul>
<li><strong>Review · 30m</strong> — Re-derive backprop, Adam, and cross-entropy from scratch on paper.</li>
<li><strong>Review · 40m</strong> — Rewrite single-head attention and a conv2d from memory.</li>
<li><strong>Review · 40m</strong> — <code>quiz</code> 20 questions across all four weeks. Final <code>notes/gaps.md</code> pass — anything missed twice becomes a week-5 Block B topic.</li>
<li><strong>Review · 30m</strong> — Read your own Day 1 code. Write 5 lines in <code>notes/month1.md</code> on what you'd do differently.</li>
<li><strong>Review · 20m</strong> — LeetCode: redo 2 problems you needed a solution for, cold.</li>
<li><strong>Review · 20m</strong> — Plan week 5 (HF fine-tuning + RAG + eval harness, per the 12-week plan) and schedule the first human mock interview.</li>
</ul>

</details>

<details>
<summary><strong>Setup</strong> · Before Day 29: weeks 5–12 environment · 2h 40m</summary>

<ul>
<li><strong>Setup · 1h</strong> — <strong>WSL2 + CUDA.</strong> Install Ubuntu on WSL2 and the NVIDIA CUDA-on-WSL driver; confirm <code>nvidia-smi</code> works inside WSL. vLLM, flash-attention and bitsandbytes all assume Linux.</li>
<li><strong>Setup · 45m</strong> — <strong>Environment.</strong> Python 3.11 venv inside WSL: <code>torch</code>, <code>transformers</code>, <code>datasets</code>, <code>peft</code>, <code>trl</code>, <code>accelerate</code>, <code>bitsandbytes</code>, <code>vllm</code>, <code>sentence-transformers</code>, <code>lm-eval</code>, <code>wandb</code>. Pin versions in <code>requirements.txt</code> the first time everything works.</li>
<li><strong>Setup · 30m</strong> — <strong>Rental account.</strong> RunPod, Lambda or Vast with a payment method and an SSH key saved; a startup script that installs the same requirements, pulls your repo and logs into W&amp;B. Test it once with a 5-minute box so the first real rental isn't a setup session.</li>
<li><strong>Setup · 10m</strong> — <strong>Repo layout.</strong> Two repos, not five: <code>post-training/</code> (folders <code>sft/</code>, <code>dpo/</code>, <code>distill/</code>, <code>grpo/</code>, <code>evals/</code>, <code>repro/</code>; Weeks 5, 6, 7 and 9 all land here) and <code>agent/</code> (Week 8). <code>notes/</code> stays in this repo. Large checkpoints and datasets stay out of git.</li>
<li><strong>Setup · 15m</strong> — <strong>CLAUDE.md additions.</strong> Keep the tutor rules; add <code>plan &lt;experiment&gt;</code> (hypothesis, configs, metric, expected result, kill criteria before any GPU rental) and <code>critique &lt;report&gt;</code> (skeptical reviewer) modes, plus the rental rule: anything &gt; 1 hour on the 4070 Super gets a 15-minute local smoke test first, and never rent without a plan-mode write-up.</li>
</ul>

</details>

## Coding practice

### LeetCode protocol

- **Brute force** — say it out loud, 2 min
- **Try, 25 min cap** — timer on
- **Ask for insight** — one sentence, not code
- **Rewrite cold** — same day
- **Redo** — +2d, +7d

Staring means you don't have the pattern yet, not that you aren't smart enough. Problems are solved by pattern recognition plus practice, and the pattern has to be installed first. So:

<ol>
<li><strong>Learn by topic, not randomly.</strong> Work the NeetCode 150 in topic order (the plan already does this). Before the first problem in a topic, spend 15 minutes: <code>teach &lt;pattern&gt;</code> — e.g. "two pointers", "sliding window", "BFS on a grid" — with one worked example and the signals that tell you the pattern applies.</li>
<li><strong>Two-minute brute force, out loud.</strong> Before any cleverness, state the dumbest correct solution and its complexity. If you can't, you don't understand the problem yet: restate it, write 2 examples by hand, check edge cases. This alone unsticks half of "staring."</li>
<li><strong>25-minute cap, no exceptions.</strong> Set a timer. At 25 minutes with no working approach, stop. Being stuck longer does not teach you more.</li>
<li><strong>Read the solution actively.</strong> Ask Claude for the idea, not the code: "what's the key insight, in one sentence?" Then try again for 10 minutes. Only if still stuck, read the full solution and annotate every line with <em>why</em>.</li>
<li><strong>Close it and rewrite.</strong> Same day, blank file, from memory. This is the step most people skip and it's where the learning happens.</li>
<li><strong>Spaced redo.</strong> Log every problem you needed help on in <code>notes/leetcode.md</code> with the one-sentence insight. Redo it cold in 2 days, then again in a week. A problem isn't "done" until you've solved it cold once.</li>
<li><strong>Track the pattern, not the problem.</strong> After each one, write which pattern it was and what signal in the prompt gave it away ("sorted array + pair sum → two pointers"). You're building a lookup table.</li>
</ol>

If a whole topic feels impossible (e.g. DP), spend one Block C on <code>teach</code> with 3 easy problems in that topic before touching any mediums. Going back to easy is not failure; it's installing the pattern.

## Study notes

### Rules that make this work

<ol><li><strong>Python block first, every day (15 min).</strong> Added 2026-09-01: the plan assumed Python fluency you are still building, and the day 1 and 2 stalls were syntax, not concepts. The block teaches the constructs the day's build needs, with a neutral 3-5 line example, before the build starts. Never skip it; never let it grow past 15 minutes.</li>
<li><strong>20-minute rule.</strong> Real effort before <code>stuck</code>. Real effort means you've printed shapes, read the error, and formed a hypothesis.</li>
<li><strong><code>SOLVE</code> log.</strong> Every use gets logged and rebuilt the next day. More than 2 per week means slow down.</li>
<li><strong>Predict before running.</strong> Output shapes, loss values after step 1, whether a change will help. Being wrong is the point.</li>
<li><strong>Rebuild days are non-negotiable</strong> (5, 12, 19). These are where learning actually happens.</li><li><strong>Nightly recall</strong> (dashed "Recall" tasks, 10 min before bed, outside the day's session time; added 2026-09-22). Read the named code once, close it, write the skeleton from memory, then check it against the file. Log only the lines you missed in <code>notes/recall.md</code>, and start the next recall by redoing last time's misses. Reading without writing does not count: it builds recognition, and rebuild days test production. Only days whose material is tested cold later get one.</li>
<li><strong>Out loud.</strong> During <code>quiz</code> and mock interviews, speak your answer before typing. Interviews are verbal.</li>
<li><strong>If a day runs over,</strong> cut Block B before Block A. Never cut LeetCode entirely; 20 min minimum.</li>
<li><strong>Falling behind:</strong> fine. Finish the week's rebuild day and review day before moving on, even if it pushes the schedule.</li><li><strong>Content revision 2026-11-09.</strong> After a syllabus audit against Stanford CS336, ARENA, current open-model configs and Reflection AI's Beam technical report (the PDF named <code>beam-model-tech-report.pdf</code>; page numbers on the cards refer to it). Day 11 is a training-dynamics lab (was transfer learning; freezing layers moves to Day 31). Day 17's <code>generate</code> has top-p. Day 20 builds RMSNorm, rotary positions and a KV cache, all required (was "pick 2 of 4"), and has a nightly recall. Day 22 builds a toy mixture-of-experts layer and has a Python block and a nightly recall; the question bank moved to Day 24. Project 1's menu compares the old parts with the new ones. Cold rebuilds from Day 26 on use the Day 20 parts. No day was added or renumbered, and no existing task changed its id, so earlier checkmarks are untouched.</li>
</ol>

[Curriculum](../README.md) · [HTML checklist](4-week-dl-plan.html) · [Continue to post-training](weeks-5-12-post-training-track.md)
