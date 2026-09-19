# Day 4 implementation notes (2026-09-07)

Running log kept by Claude during the day 4 session. Sections: decisions not
in the spec, things changed, tradeoffs, other things you should know.
Newest entries at the bottom of each section.

## Decisions not in the spec

- Session start state (verified from the repo): `week1/day4_module_mlp.py`
  and `week1/data.py` do not exist yet; nothing from day 4 has been built.
  The "handoff from day 4" was a plan-only handoff, so the whole day 4 card
  runs from the top.
- Order of the day: Python block (15m) -> 5-min verbal re-checks -> relu
  experiment (2 lines, day 3 file) -> build -> Adam theory -> LeetCode ->
  quiz -> profile update -> commit. Re-checks go BEFORE the relu experiment
  because the experiment is itself the answer to one of them (regrouping).
- Python block scope is held to exactly the three constructs on the card:
  inheritance, `super().__init__()`, `*args/**kwargs`. `**kwargs` is taught
  as "a dict of the leftover keyword arguments" only; no unpacking-into-calls
  beyond what the build needs.
- `week1/data.py` will hold the Dataset class and a `get_loaders()` helper;
  `week1/day4_module_mlp.py` imports from it. Chosen so day 5's rebuild has
  a clean two-file target to reproduce.
- The train/val split will be a fixed 55k/5k slice of the MNIST training
  set (not random) so results are reproducible across runs without a seed
  argument; test set stays untouched until the very end.

## Things changed

- (none yet)

## Tradeoffs

- (none yet)

## Other things you should know

- `notes/learner-profile.md` is gitignored (done on day 3), but `CLAUDE.md`
  and `.claude/` are still tracked in git, so the day 3 carry-forward item
  "untrack CLAUDE.md / .claude" is NOT done. Left for the commit step at the
  end of the day; it needs your decision.

- Python block ran clean: inheritance and super() checks both right first
  try; only wobble was writing a 1-tuple as ('b') instead of ('b',). Day 2's
  one-element-tuple rule was re-shown, not re-taught. Block finished on time.
- Re-checks: -log p (landed, gradient half restated), shape table 6/6,
  requires_grad opt-in (landed on third rep, retire it), batch slice still
  cold: wrote X_train[k*2:(k+1)] first; re-derived from a 3-row table with
  B=64, then 192/256 correct. Slice form stays on the re-check list for day 5
  (the rebuild day will test it anyway).
- Relu experiment run by Claude on a temp copy (he asked; his day 3 file
  is untouched). Three relu calls existed, not two (line 74 shape-check line
  too). Result: 87.2% test acc, epoch-end losses 0.58/0.55/0.49. Lower than
  the ~92% predicted because the two tiny 0.01-scale inits multiply to a
  0.0001-scale effective matrix and gradients through the product are scaled
  by the other tiny factor, so 3 epochs undertrains it. Explained to him as
  "the cap is ~92%, this run did not reach the cap".
- nn.Module build: fc2 line and the whole forward() written correctly first
  try from a spec block. One stray line, `x = shape[::64]` in the class body:
  he read the spec's "Inputs: x is a batch of shape (64, 784)" as something
  to write. Spec-block fix going forward: label context lines "GIVEN (do not
  write)" so only the Write lines read as asks.
- Param-count check stalled ("Not sure") because counting numbers from a
  shape was never stated; one (2,3) example fixed it, then 101,770 correct.
- Smoke test written solo and correct: (64,10), four param shapes, 101770.
- Clarification: "why is forward run when it's never called?" Gap: I asserted
  model(xb) calls forward without the mechanism. Fixed with __call__ anchored
  to his own __sub__ from micrograd plus a Doubler example; check 16 / twice
  correct. Rule candidate for CLAUDE.md: when a framework calls your method
  for you, show the dunder that does it, anchored to __sub__.
- Dropped the hidden=256 self-check exercise after asking twice; his two
  questions were better uses of the time. Tradeoff: one less count rep.
- week1/data.py: MNISTDataset written solo, correct first try (tested by
  Claude with a fake 5x784 tensor: len 5, item shape (784,), label tensor(9)).
  Decision: asked him to call super().__init__() in the Dataset even though
  torch's Dataset does not require it, so the "override __init__ in a
  subclass -> call super first" habit has no exceptions to remember yet.
  Decision: the Dataset takes ready-made tensors (X, y) rather than loading
  MNIST itself, so it is testable with fake data and the split logic lives
  in one place (get_loaders, next).
- get_loaders took three rounds: (1) he typed my GIVEN description lines
  (train.data / train.targets) as bare statements and left X, y, train_ds as
  "#Notsure"; (2) reshape landed on the train_ds line, batch_size hardcoded
  to 64; (3) all fixed except a typo, reshape(60000, 78). Second time today
  a GIVEN/description line got typed: descriptions of attributes now go in a
  table, never in code font on their own line.
- My mistake: I tested get_loaders with cwd=week1, so root='data' resolved to
  week1/data and re-downloaded MNIST there (~60 MB). Checked contents (only
  MNIST/raw, gitignored) and deleted it. All tests now run from the repo
  root, which is also how he runs the script.
- Training loop with torch.optim.SGD: he wrote everything solo (loader,
  optimizer, both loops, zero_grad/backward/step order, print indentation)
  except `logits = model(xb)`, which he had already written as out=model(xb)
  in the smoke test; a pointer to that line fixed it. Run: last-batch loss
  0.279 / 0.217 / 0.123 over 3 epochs.
- Decision: lr=0.1 for SGD (day 3 used 0.5 with 0.01-scaled init; nn.Linear's
  default init is larger). I started a reference run to confirm 0.1 vs 0.5
  and he declined the tool call, so 0.1 was chosen as the standard safe value
  without measurement. It trained fine.
- Decision (order change): doing the train/val split + evaluate() BEFORE the
  Adam swap, not after as listed. Reason: comparing SGD vs Adam needs a
  validation accuracy number; last-batch loss is too noisy to compare on.
  It also puts Adam directly before the Adam theory block.
- Train/val split: 12 of 13 lines right first try. Silent bug
  `y_val = y[:55000]`, then `y[:5000]`, then correct `y[55000:]`. Cause was
  my spec wording: "the same slice of y" on the y_val line; he read "same
  slice" as "same as the y line above" (y_train). Spec fix: write the target
  as "y sliced with the SAME brackets as X_val". Used as a diagnosis rep:
  gave him the symptom (val labels 5,0,4,1 = first train labels), he found
  the line. Verified by comparing all 5000 val labels to y[55000:].
- evaluate(): my 3-part concept check got a flat "Not sure" (compound
  question, ~2.5h in; profile already warned about both). Split to one
  counter question, answered at once. Function then written with 3 bugs:
  name typo `evalute`, `correct, total = 0` (unpack of a single int), and
  `logits = xb` (model never called, silent, would report ~0%). Second time
  today the "call the model" step was the dropped one -> carry to day 5.
  After fixes, tested by Claude on an untrained model: val acc 0.106, i.e.
  chance, which is the sanity check that the function and labels are right.
- Tradeoff: he left `return` inside the `with` block (after the for). It is
  correct, so I did not ask him to move it.
- Epoch-loop wiring (model.train(), val_acc = evaluate(...), print) correct
  first try; he doubted line 39. Clarification: method vs plain function
  (obj.f() vs f(obj)) and when a call needs `var =`. Gap: I had used both
  forms all day without ever laying them side by side. Table fixed it.
- Results, 3 epochs, batch 64, single run each, no seed set:
    SGD  lr=0.1    val acc 0.9378 / 0.9574 / 0.9650
    Adam lr=0.001  val acc 0.9576 / 0.9702 / 0.9708
  Limitation: one run per optimizer with different random inits, so the
  0.6-point gap at epoch 2 is suggestive, not established. Adam's clear
  advantage is speed: its epoch-0 score equals SGD's epoch-1 score.
- Decision: Adam lr=0.001 (the library default), not tuned. My stated
  expectation (0.96-0.975) was an estimate, not measured beforehand.
- Test loader: 5 of 6 new lines right; missing X_test reshape surfaced as a
  mat1/mat2 error only after 3 epochs (late-failing code). Taught how to
  read the 1792x28 message; he added the reshape himself.
- Final build numbers (Adam lr=0.001, 3 epochs, batch 64, one run, no seed):
  val 0.9592 / 0.9690 / 0.9688, TEST 0.9654. Day 3 raw-tensor SGD was 0.971
  on test; the gap is within run-to-run noise for unseeded single runs and
  the two runs differ in train-set size (55k vs 60k), init, lr, and optimizer.
  Not a regression, not evidence either way.
- Decision: no torch.manual_seed in the day 4 script. It was not in the spec
  and seeding is a day 5/6 topic (reproducibility); flagged so the numbers
  above are read as single samples.
- nn.Sequential and state_dict are on the plan card but were NOT in your
  session prompt and were not taught. Carry-forward to day 5/6 (state_dict
  is needed for day 6 checkpointing).
- Adam theory: first moment + bias correction (1.9, 1.9/0.19 correct), second
  moment (corner-pixel knob: all five values correct), then a flat "not sure"
  on the contradictory-knob check because I asked two things at once AGAIN
  (third compound-question stall today). Split -> answered instantly. His
  own-words summary: "one moment smooths the direction, the other scales
  each knob". Hole-poke (drop m, use g/sqrt(v)): he got "+lr then -lr, back
  and forth". Decision: taught the ratio as "agreement between recent
  gradients" with a 3-knob table rather than the usual signal-to-noise
  phrasing. Not covered: epsilon's role beyond div-by-zero, AdamW/weight
  decay (day 6), beta values as tunables.
- He asked mid-session to add notes/ to .gitignore; done (one line appended).
  Found he had already committed mid-session (7a8f71d "phase 1 day 4"), which
  tracked this notes file and solve-log.md. .gitignore does not untrack
  already-tracked files; untracking needs `git rm --cached`, NOT done, left
  for his decision. Side effect to know: the plan commits notes/debug-patterns.md
  (day 5), notes/regularization.md (day 6) and notes/gaps.md (day 7); with
  notes/ ignored those will silently not be committed.
