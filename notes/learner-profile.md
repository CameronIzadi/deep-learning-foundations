# Learner profile

Updated by Claude at the end of each teaching day. Consulted at the start of each
session before planning the day's teaching. Three sections per day: struggled,
clarified, solid. Plus a running Python fluency tracker and a carry-forward list.

## Python fluency tracker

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

## Carry-forward (not yet taught/done)

- tanh and exp ops for the Value engine — deferred from day 2 to day 3
  morning (~10 min each, pattern is set; needed for the neuron).
- Day 2 LeetCode moved whole to day 3: Valid Anagram (introduces dicts),
  Best Time to Buy/Sell Stock.
- Slicing `[a:b]` was promised "properly in the LeetCode block" during the
  a[1] vs a[1:2] discussion — deliver it, don't leave the hook unlanded.
- Day 3 re-checks from quiz: topo-order rationale (Q4 zero), requires_grad
  opt-in / data-vs-knob (Q1), Karpathy-bug precise statement (same OBJECT
  twice, any op, 6-vs-3 numbers).
- einsum basics — deferred from day 1; must land before week 3 attention.
  ~30-45 min once shapes/broadcasting are automatic.
- The 20 tensor exercises from day 1 (shape manipulation, broadcasting puzzles,
  batched matmul) — only partially replaced by inline drills.
- Day-1 reading-order-walk miss: re-checked day 2 warm-up, passed cleanly.
  CLOSED. Bridge to real torch tensors: done day 2 morning. CLOSED.
