# Learner profile

Updated by Claude at the end of each teaching day. Consulted at the start of each
session before planning the day's teaching. Three sections per day: struggled,
clarified, solid. Plus a running Python fluency tracker and a carry-forward list.

## Python fluency tracker

Status as of day 3 (2026-09-04):

- New this day (verify retention): dicts (`{}`, `d[k] = v`, `.get(k, 0)`,
  `.items()`, `==` between dicts) — wrote the counting idiom solo in Valid
  Anagram after one fill-in; slicing `[start:stop:step]` incl. defaults and
  the batch expression `X[k*B:(k+1)*B]` (derived it himself, then wrote
  `k::64` and `k*2` variants under load — the FORM is not yet automatic);
  `%` for "every N steps"; `//`; `.item()`; `.mean()`/`.sum()`; `@`;
  `.argmax(dim=1)`; `.requires_grad_()`; `torch.zeros(n)` vs
  `torch.tensor(v)`; `from typing import List` + `Solution().method()` for
  local testing; relative paths resolve from the terminal's cwd, not the
  script's folder.
- Reused well: `with torch.no_grad()`, `+=`/`-=` in-place, accumulator list
  for the loss curve, seen-set `in` for dict keys, comma-makes-a-pair for
  `.items()` loop vars.
- Recurring stall, 4 times today: computed-but-discarded results
  (`X.reshape(...)`, `torch.relu(h)`, `loss_i.mean()`, day 1 too). Rule now:
  a method that returns a new tensor does nothing without `=`. Check day 4.
- Still not seen: comprehensions, enumerate/zip (day 5), string methods,
  `**kwargs` (day 4). Day 2's "closures still shaky" untested today.

Status as of day 2 (2026-08-30):

- New this day (verify retention): defined a function from scratch UNPROMPTED
  (`def loss(w): return ...` — was on the not-yet list, now off), f-strings
  incl. `{x = }` debug form, `with` blocks (open, no_grad), nested def +
  storing functions as attributes (closures — still shaky, see struggled),
  recursion (connected it to call-stack LIFO himself), `assert cond, msg`,
  `pass`, `**` power, one-element tuple `(x,)`, keyword args reinforced.
- Reused well: seen-set pattern (recognized visited-set as Contains Duplicate
  pattern), accumulator pattern (+= grads), reversed().
- Still not seen: dicts (arrives with Valid Anagram), slicing `[a:b]`
  (promised during LeetCode block after a[1] vs a[1:2] came up), comprehensions.
- Syntax-vs-concept pattern held on day 2 but improved: wrote __sub__ entirely
  solo and correctly, first operation built with zero scaffolding.

Status as of day 1 (2026-08-27):

- Can now do (learned today, verify retention tomorrow): for-loops over a tuple
  with `reversed`, accumulator pattern (record-then-update), `append`, `return`,
  expressions vs statements, tuple vs list literals, `prod`, `if`/`not`/`raise`,
  creating instances, calling methods, passing `self.attr` and function calls as
  arguments, `()` call vs `[]` lookup vs literals, script runs top to bottom.
- Learned during LeetCode block: `range(n)` and `range(start, stop)` (three
  rounds — first looped over a bare int, then used one-arg form for a start,
  then wrote range(i+1, i+1) empty range; the slots-have-meanings framing
  fixed it), nested loops, early return from inside a loop, `len`. Solved Two
  Sum brute-force with a real debug cycle off the judge's "null" output.
- Also learned (Contains Duplicate): `set()`, `.add`, `in`/`not in` as
  expressions, `True`/`False` capitalization, the seen-set pattern, and why
  hash lookup beats scanning (landed via the stride-formula analogy). One
  mirror-image bug: in a value-loop he indexed with the value (`nums[i]` with
  i holding a value) — positions-vs-values needs one more day of reps. Naming
  loop variables for their contents (x not i) fixed the reflex.
- Not yet seen: dicts, string methods, slicing syntax (`[a:b]`) in Python
  itself, comprehensions, defining functions from scratch unprompted.
- Both day 1 LeetCode problems accepted (Two Sum brute force, Contains
  Duplicate with set). TLE on Two Sum's pair-approach for Contains Duplicate
  was shown live, which motivated sets well — keep "hit the wall, then hand
  the tool" ordering for new data structures.
- Pattern: concepts land fast, syntax is the bottleneck. Fill-in-the-blank
  templates and neutral mini-examples (Dog/Box style) unblock him quickly.
  Expect LeetCode block to build fluency; watch whether scaffolding can shrink.

## Day 1 (2026-08-27) — tensors: memory layout, strides, view, broadcasting

Struggled (needed multiple rounds):
- Nearly every stall was Python mechanics, not concepts. Specific stalls: loop
  variable is a value not an index; growing a list; computed-but-discarded
  expressions; missing `return`; empty `T()` constructor call; asking a tuple
  `is_contiguous` instead of `self`.
- `storage_offset` took three passes (why 4, why it carries through view). What
  finally landed: side-by-side window diagrams on the buffer + "offset = slot of
  element (0,0)".
- Conflated data with layout once (thought writing 99 into storage changes
  contiguity). Root cause: `list(range(12))` made slot numbers equal values.
  Consider non-identity buffer values in future examples.

Clarified (one round):
- Why strides come from new_shape not self.shape in view.
- `()` vs `[]` (resolved with the four-jobs table).
- Broadcasting rank vs size confusion ("can't mix 2D with 3D") — fixed by one
  padded example.

Solid (got it fast, predicted correctly):
- Stride price-list model; predicted contig strides (12,4,1) unprompted.
- Transpose-copy stride (3,1) vs view (1,4) distinction; connected them himself.
- Broadcasting rules: 5/5 on drills including the double-stretch case; restated
  the rules accurately on first try.
- Stride-0 broadcast exercise: built it with his own T class, correct outputs.

What worked (keep doing): walk-the-buffer derivations with slot numbers under
labels; his own code as evidence ("is_contiguous never reads storage"); fill-in
blanks for syntax-blocked moments; prediction-before-running catching the
contig_strides(self.shape) bug.

Quiz: 4.5/5. Missed the manual reading-order walk (charged row price for a
column move, ignored offset for element (0,0)); rule-based contiguity test,
view/reshape mechanism, broadcasting (incl. double stretch), and stride-0
shared-slot reasoning all solid. Re-check the walk within a day or two and on
rebuild day 5.

## Day 2 (2026-08-30) — autograd: torch vocabulary + scalar micrograd engine

Struggled (needed multiple rounds):
- Closures / def-vs-call: "n = outer() vs n()" took three passes. He thought
  return-at-base-case cancels pending callers, and that calling the stored
  function re-runs the factory. What landed: numbered pause/resume worker
  trace, then HE connected it to stack LIFO unprompted (keep that as anchor).
- Knob-vs-readout framing: early on tried to "turn the loss lower" directly;
  pedal/speedometer framing fixed it.
- Translating a math rule to code (pow): knew n·x^(n-1) verbally, froze on
  representing it; the word→identifier mapping table unblocked immediately.
- Topological-order rationale: walked twice in-session, still quiz zero (Q4).
  RE-CHECK DAY 3.
- Data-vs-knob: quiz Q1 called unmarked x "a knob". requires_grad opt-in
  needs one more rep. RE-CHECK DAY 3.
- Filling _backward blanks: first attempt multiplied whole Value objects and
  used self.data as the add rate; fixed once "share = out.grad × local rate"
  was re-anchored to the derived rate table.

Clarified (one round):
- Seed = 1.0 (asked what "seed" means; metaphor was never literally defined —
  method fix below). Also seeded with self.data once; the 7×-scaled printout
  made a good diagnostic lesson.
- (self, other) tuple vs self+other in the birth record (RecursionError
  discussion + comma-makes-bag example).
- out._backward = _backward as plain attribute assignment (mapped to his own
  self.data = data).
- Why wiggle-check when the formula exists (asked twice; "referee/unit test
  for a derivative" framing settled it, plus test-code-is-a-suspect lesson
  from the (tw - tx) typo).
- a[1] drops the dim vs his (1,4) guess (correct for a[1:2] — wrong intuition
  was right for a different object again, that framing keeps working).

Solid (got it fast, predicted correctly):
- Morning bridge: predicted stride/offset/contiguity of real torch tensors
  3/4, self-corrected transpose-view stride from his own contradiction.
- Chain rule as multiplied exchange rates: derived mul rates from wiggles
  solo, derived sub rates (+1/−1) solo, wrote __sub__ 100% solo.
- Quiz Q2/Q5 clean: mul-node pushes and the full two-node-split backward walk
  under quiz pressure (22 → c=22, k=66).
- The day's big insight, stated by him: "you can split any formula into nodes
  and it's just the rules we already defined."
- Caught that grad_fn addresses matched a and b (graph shares nodes) himself.

Method notes: engine milestone hit — his engine matches torch (-16) and he
hand-assembled -16/-24 from his own notes. Quiz 3/5 (misses above). Fatigue
visible in last hour (two flat "not sure" stalls); heavy new-construct
teaching (closures, recursion) should land earlier in the day.
Clarification-count trend: roughly flat vs day 1 (~8-9), dominated by two
constructs (closures, node-splitting) — rules added for both; watch day 3.

## Day 3 (2026-09-04) — manual training loop: linear, logistic, MNIST MLP

Struggled (needed multiple rounds):
- Translating an explanation into the implementation ask. Three turns went
  bad the same way: idea explained + "write it" in one turn → code that
  copied the counterexample (ReLU regrouping formula), skipped a step
  (accuracy without the `==`), or scrambled the loop order (logistic loop,
  six bugs). HE named the pattern himself: "you introduce topics and then
  immediately go to implementing rather than checking first". Two rules
  added to CLAUDE.md (explain→CHECK→implement; spec-block asks). After the
  rules: softmax/cross-entropy went concept → 3 number checks → one clean
  `F.cross_entropy` line, and the argmax/accuracy block went in one round.
- Update rule as if-branches (`if w.grad < 0: w += lr`). Sign-descent
  intuition; fixed by showing `w -= lr * w.grad` does sign AND scale.
- Slice form under load: `k::64`, then `k*2` both sides, then `2` vs `64`.
  Each fix was one round, but three rounds total. The batch-size-2 example
  from the Python block leaked into the size-64 loop verbatim.
- Cross-entropy "why -log and not 1-p": derived in the morning, quiz answer
  was "so it's positive". RE-CHECK DAY 4 with the 0.99-vs-4.6 table.
- Shape table under quiz pressure: bias as (64,) not (128,), relu output as
  (64,). Right-alignment of broadcasting is not automatic yet. RE-CHECK DAY 4.

Clarified (one round):
- "batch number" (undefined term → defined with the 3-chunk table).
- X[2:4] giving 500 not 300 (flat-buffer vs row intuition; right for the
  1D object again — that framing keeps working).
- Comma vs colon inside brackets (`X[k*2,(1+k)*2]`).
- "how do I print every 20 steps, slice the loss?" → `%`.
- `loss.grad.zero_()` → grads live on knobs (his own Q2 answer fixed it).
- "confidently wrong" undefined in quiz Q2; "clarify Q3" (three-part quiz
  question was too compound — split it).
- `.get` used on `torch.tensor(128)` vs `torch.zeros(128)` (value vs shape).
- Local run of a LeetCode class (`List` import, instantiate-then-call).
- How `F.cross_entropy` uses the labels (walked a 2×3 table; four questions
  in one message, all answered by the same walk — he said "I understand it a
  lot better now").

Solid (got it fast, predicted correctly):
- Day 2 re-checks: topo-order rationale (landed), same-object-twice bug
  mechanism (`=` vs `+=`, verified 6 and 2 in his engine). requires_grad
  opt-in MISSED again ("can't tell from the two variables") → fixed by
  printing w.grad/x.grad; third rep needed.
- Python block: dict fill-in first try, `{'b':1,'a':3,'n':2}` predicted;
  all four slicing predictions right.
- Noise-floor reasoning, sign of w2 once shown how to predict, loss-too-good
  diagnostic (0.02 on the same 64 images) once pointed at.
- Softmax by hand: 1.43 / 2.30, then the shift check [0,0,-10] → [.5,.5,0]
  fully solo, then the cross_entropy 2×3 check 0.42/2.66/1.54 solo.
- LR quiz question: full marks, including which failure is recoverable.
- Valid Anagram: plan stated correctly before code; three mechanical fixes
  (== vs in, elif, append vs d[k]=), then two logic fixes (t unused, return
  inside loop), then accepted.

Method notes: 97.1% MNIST test acc with raw tensors, loss curve saved,
committed d84f5f8. Quiz ~3/5. Block A ran ~1h over; Block C cut to one
problem. Clarification count ~9-10, flat vs days 1-2 for the third day, but
the mix shifted: Python-block constructs caused ~2, while "instruction
unclear / concept not checked" caused ~5. The two new rules target that
category directly; day 4 is the test of whether they cut the count.
Fatigue again visible after ~2.5h (four bugs in six lines at the MNIST
forward pass); a 5-min break was prescribed at that point.

## Carry-forward (not yet taught/done)

- Day 4 morning re-checks (5 min, verbal): why -log p and not 1-p (numbers
  0.99 vs 4.6, and the flat-sigmoid/steep-log cancellation); the MNIST shape
  table incl. bias (128,) right-aligned; requires_grad opt-in (third rep);
  `X[k*B:(k+1)*B]` written cold.
- Two-line experiment for day 4: remove the relu, confirm ~92% (regrouping
  argument, quiz Q5 miss).
- LeetCode moved to day 4: Group Anagrams (medium, needs dict-of-lists, and
  `sorted(s)` as a key), Best Time to Buy/Sell Stock (easy). Plus day 4's own
  Top K Frequent / Product of Array Except Self — that is four; cap at 45 min,
  do Group Anagrams + Best Time first.
- tanh and exp ops for the Value engine: parked to day 7 review (not needed
  by days 3-6).
- einsum basics — deferred from day 1; must land before week 3 attention.
- The 20 tensor exercises from day 1 — only partially replaced by drills.
- CLAUDE.md / .claude are meant to be untracked from GitHub (asked day 3);
  confirm `git rm --cached` was done and the .gitignore lines exist.
