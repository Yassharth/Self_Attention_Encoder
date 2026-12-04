# Review 3, in Plain Language

> **Provenance.** A snapshot of the live companion document
> (<https://claude.ai/artifact/CMypEeP35UFJZSpeMzJB4x>), which remains the editable
> copy. Written for reading before the viva: it assumes no maths and explains every
> symbol, number and claim on the Review 3 slides.

Read §1 and §2 first — once the shapes make sense, every slide in the deck is about
one of three things: how big a tensor is, how long it takes, or whether a difference
is real.

---

## 1. The notation, decoded

The single most useful distinction: **some of these letters count things, and some
say how many numbers describe one thing.** Confusing the two is what makes the shapes
look arbitrary.

| Symbol | Name | Count or dimension? | In this project | What it actually is |
| --- | --- | --- | --- | --- |
| **N** | batch size | a **count** | 32 | How many reviews are processed together in one go. Pure bookkeeping — it exists because GPUs are faster on 32 reviews at once than on one review 32 times. It has nothing to do with meaning. |
| **L** | sequence length | a **count** | 256 | How many word-slots each review has. Not how many words the review really had — every review is cut or padded to exactly 256 so they stack into a neat rectangle. |
| **E** (= d_model) | embedding dimension | a **dimension** | 128 | How many numbers are used to describe **one word**. Each word is a list of 128 numbers — a vector. This is the only place "meaning" lives. |
| **H** | number of heads | a **count** | 4 (2/4/8 in the ablation) | How many separate ways the model looks at the sentence at the same time. |
| **d_k** | per-head dimension | a **dimension** | E / H = 32 | How many of those 128 numbers each head gets to work with. With 4 heads, each head gets 32. |

### The two that cause the most confusion

**E is not a count of features you chose.** Nobody listed 128 properties of a word.
The 128 numbers are learned, and no individual one means anything nameable. Think of
it as: instead of labelling a word with one tag, you give it 128 dials, and training
decides where the dials sit so that words used alike end up with similar settings.

**d_k is E split up, not E repeated.** At 4 heads the model does not run 4 copies of a
128-number job. It cuts the 128 numbers into 4 slices of 32 and gives one slice to
each head. That is why slide 7 can say the parameter count is identical for 2, 4 and
8 heads: the same 128 numbers are being divided differently, not duplicated.

### A vector, a matrix, a tensor

These are just arrays with different numbers of axes, and the slides use all three:

- A **vector** is a list of numbers. One word is a vector of length E = 128.
- A **matrix** is a grid. The attention map for one head is a matrix of size L × L = 256 × 256.
- A **tensor** is the general word for any of these, with any number of axes.
  `(N, L, E)` is a tensor with three axes.

When the deck writes a **shape** like `(N, L, E)` it is naming the axes of a box of
numbers in order. `(32, 256, 128)` means: 32 reviews, each with 256 word-slots, each
slot described by 128 numbers. Multiply them out and that one box holds 1,048,576
numbers.

### Why L × L is the one that hurts

The attention step asks, for every word-slot, how much it should pay attention to
every other word-slot. That is a 256 × 256 table — 65,536 numbers — **per head, per
review, per layer**. At 8 heads, 32 reviews and 2 layers that is 33.5 million numbers,
and training has to keep several copies for the backward pass.

Notice what happens if L doubles to 512: N, E and H are unchanged, but L × L goes from
65,536 to 262,144 — **four times bigger**. That one fact is the whole of slides 11
and 12.

---

## 2. One batch, traced end to end

Here is a single pass through the model with real numbers, so the shapes stop being
abstract. Start with 32 IMDb reviews.

| Step | What happens | Shape afterwards | In words |
| --- | --- | --- | --- |
| 1 | Reviews cut or padded to 256 tokens | `(32, 256)` | 32 reviews × 256 word-slots. Each entry is a single whole number — a word's ID in the vocabulary. |
| 2 | Look up each word's vector | `(32, 256, 128)` | Each ID is swapped for its 128-number vector. The box is now 1,048,576 numbers. |
| 3 | Add positional encoding | `(32, 256, 128)` | A position-specific pattern is **added** to each vector, so slot 5 differs from slot 50. Nothing changes size. |
| 4 | Project to Q, K and V | three boxes of `(32, 256, 128)` | The same words, re-described three ways: as a question (Query), as a label (Key), as content (Value). |
| 5 | Split into heads | `(32, 4, 256, 32)` | The 128 numbers are cut into 4 slices of 32. No numbers are created or destroyed — only re-labelled. |
| 6 | Every slot scores every slot | `(32, 4, 256, 256)` | **The expensive one.** 8.4 million numbers. Each head now holds a 256 × 256 table of who-looks-at-whom. |
| 7 | Softmax, then multiply by V | `(32, 4, 256, 32)` | Each slot becomes a blend of the content it chose to look at. |
| 8 | Glue the heads back together | `(32, 256, 128)` | Back to the original shape. |
| 9 | Repeat steps 4–8 for layer 2 | `(32, 256, 128)` | Two layers, so all of this happens twice. |
| 10 | Average over the real word-slots | `(32, 128)` | Each review collapses to one 128-number summary. **This is where the padding bug lives.** |
| 11 | Final linear layer | `(32, 2)` | Two numbers per review: one vote for negative, one for positive. |

### Three things to notice

**Step 5 is free.** Splitting into heads does not copy anything. It is the same memory
read with different bookkeeping — the numbers are not touched. That is what the brief
means by "without python loops", and it is why the parameter count does not change
with head count.

**Step 6 is where the money goes.** Everything else in the list is roughly
proportional to L. Step 6 is proportional to L × L. Double the review length and steps
1–5 double while step 6 quadruples.

**Step 10 is where the padding ablation bites.** If a review is 100 real words padded
to 256, the honest average divides by 100. The buggy version divides by 256, mixing
156 slots of nothing into the review's summary. The prediction then depends on how
much padding the review happened to receive — which depends on the other reviews in
its batch. Slide 6 is entirely about that sentence.

---

## 3. The vocabulary of the experiments

These words appear on almost every Task 4 slide.

**Seed.** Training starts from random numbers and shuffles the data randomly. A seed
fixes that randomness, so the same seed gives byte-identical results and a different
seed gives a slightly different model. Training the same configuration under 5 seeds
gives 5 models that differ only by luck — which is how you find out how much of a
result is luck.

**Arm.** One configuration in an experiment. "Four arms" means four versions of the
model that differ in exactly one documented way.

**Ablation.** Removing or changing one component to see what it was contributing. The
word comes from surgery. If removing it changes nothing measurable, it was not doing
what you thought.

**Noise floor.** The smallest difference that is distinguishable from chance. The test
set has 25,000 reviews, and the model gets roughly 87.8% right. The arithmetic
(±1.96 × √(p(1−p)/n)) gives **±0.41 percentage points**. So a model scoring 87.9% and
a model scoring 87.6% have not been shown to differ — that gap is inside the
measurement error of the test set itself.

**Confidence interval.** A range stated with a result. `[−0.48, −0.29]` means: the
real difference is somewhere in that range. If the range **includes zero**, "no
difference" is still a live possibility and no claim can be made. If it **excludes
zero**, the effect is real. Reading the verdict column on slide 4 is exactly this
test, eleven times.

**Paired.** The sharpest tool in the deck. Instead of comparing the average of arm A
to the average of arm B, compare seed 0 of A against seed 0 of B, seed 1 against
seed 1, and so on, then look at the five differences. Both arms in a pair started from
the same random numbers and saw the data in the same order, so the shared luck cancels
out and a small real effect becomes visible. Without pairing, the 0.39-point
positional-encoding result would have been buried in seed-to-seed variation.

**Why five seeds and not one.** This is the mistake that had to be corrected between
Review 2 and Review 3. A single run of each arm gives two numbers and no way to know
whether their difference is meaningful. The Review 2 claim "positional encoding does
not matter" came from exactly that: a gap of 0.12 points measured against a noise
floor of 0.41. The experiment could not have detected the effect even if it was there
— and it was.

---

## 4. The vocabulary of the hardware

These appear on the Task 5 slides.

**Logit.** The raw score before it becomes a probability. The model outputs two numbers
per review; whichever is larger is the predicted label. Logits matter on slide 6
because they show *how close* a decision was: a logit moving by 4.44 is not a rounding
error, it is the model changing its mind.

**Peak VRAM / peak allocated.** The most GPU memory in use at any single instant during
a step — the high-water mark, not the total moved. It matters because exceeding the
card's memory does not make training slow, it makes it stop.

**Why not `nvidia-smi`.** That tool reports what the whole process reserved from the
operating system, which includes a few hundred megabytes of fixed overhead plus memory
PyTorch is holding in reserve but not using. It over-reports, sometimes badly.
`max_memory_allocated()` asks PyTorch for the actual live tensor bytes, which is the
number the brief wants.

**Kernel.** A single program that runs on the GPU. One training step launches hundreds.
The profiler on slide 13 attributes time to individual kernels by name — that is how a
vague "PyTorch is faster" became a specific "18.6 ms is spent cloning a tensor".

**GEMM.** General Matrix Multiply — the actual mathematics of attention, and the part
everyone assumes is the bottleneck. Slide 13's finding is that GEMM time was **equal**
between the two arms, so the mathematics was never the difference.

**Elementwise.** An operation touching every number in a tensor one at a time: add
this, divide by that, replace where masked. Each is trivial arithmetic, but on a
512 MiB tensor the cost is entirely in reading and writing memory. Three such passes
over the L × L tensor are the whole gap on slide 13.

**Memory-bound.** The GPU is waiting on memory rather than on arithmetic. This is why
the gap grows with L: the arithmetic per number is constant, but the tensor being
hauled around grows as L².

**fp32 and fp16.** How many bits each number uses — 32 or 16. Half the bits means half
the memory and faster arithmetic, with less precision. It also means a smaller maximum
value: fp16 tops out at 65,504, which is why the Task 3 report insists on `finfo.min`
instead of the common `-1e9` for masking. Minus one billion does not fit in fp16.

**Fused kernel.** One program doing what would otherwise be several, without writing
the intermediate results to memory. The fused attention kernel computes the 256 × 256
attention table in small on-chip tiles and **never stores the whole thing**. Same
answer, same arithmetic, a fraction of the memory traffic. That is the entire
explanation for the 6.99× on slide 11.

**HBM and SRAM.** The GPU's main memory (large, comparatively slow) and the tiny
scratchpad on the chip itself (small, very fast). Fused attention wins by keeping work
in SRAM instead of making round trips to HBM.

**O(L²) and O(L).** Shorthand for how a cost grows as the input grows. O(L²) means
doubling the review length quadruples the cost; O(L) means it merely doubles. Slide 12
turns this from a claim into a measurement by fitting the slope of the measured memory
— 2 and 1 are the predicted slopes, 1.81 and 0.92 are what the GPU actually did.

---

## 5. Slides 1–4: setting up

**Slide 1 — Cover.** Review 2 proved the hand-built attention module computes the
identical function as PyTorch's, to 8.9 × 10⁻⁸ (a difference in the eighth decimal
place, which is just floating-point rounding). Review 3 is what that proof bought:
experiments whose numbers mean something, because the thing being measured was known
to be correct first.

**Slide 2 — Scope.** 65 training runs and 48 benchmark cells. The 65 is 13
configurations × 5 seeds. The 48 is 3 implementations × 4 review lengths × 2 number
formats × 2 modes (training and inference).

The RTX 4070 note matters more than it looks. FlashAttention — the fast fused
attention kernel — is only available on newer GPUs. The plan assumed Kaggle's free
cards (P100 and T4), which are too old and would have been locked out of it. The 4070
is new enough, so the benchmark the brief asks for actually ran rather than a
watered-down substitute.

**Slide 3 — The noise floor.** The most important methodology slide in the deck.
Before running anything, work out how large a difference the test set can even detect:
**±0.41 points**. Anything smaller is indistinguishable from re-rolling the dice.
Decide this first, because deciding afterwards means deciding once you already know
which answer it would give you.

The table on the right is a self-check. The same base model appears in four different
ablation groups under four different names, reached through four different config
files. If the experiment runner were leaking state between runs — a cached value not
cleared, a random seed not reset — those four columns would disagree. They agree to
0.01 points, which is a rounding boundary rather than a real difference. It is cheap
evidence that the harness is sound.

**Slide 4 — The scoreboard.** Eleven arms, ten of which show no detectable effect, one
of which does.

Ten null results is not a failure. It is what happens when experiments are designed so
they *could* fail. The alternative — one seed per arm, no intervals — would have
produced a livelier table in which every arm appeared to show something, and none of
it would have been knowledge.

The parameter column is doing quiet work: every arm has 3,597,058 parameters, so no
arm is winning by being bigger. The single exception is learned positional encoding,
which adds a 32,768-entry lookup table — and still does not come out ahead.

---

## 6. Slides 5–8: the ablations

**Slide 5 — The padding setup.** Reviews have different lengths but have to stack into
a rectangle, so short ones get `<pad>` filler. Padding can leak into the answer in two
independent places:

1. **In attention.** Real words can "look at" the filler and treat it as content. The
   fix is to force those scores to minus-infinity before the softmax, so the filler
   gets zero attention.
2. **In pooling.** Averaging across all 256 slots instead of just the real ones divides
   by the wrong number and mixes nothing into the summary.

Crossing the two gives four arms. The prediction, written down beforehand: A (both
fixed) best, D (neither) worst. Arm C — attention masked correctly but pooling
careless — is the one that shows up most often in real code, because the mask is the
part people remember.

The epoch table shows the prediction was right *early*: at epoch 1 the arms span a
full point in exactly the predicted order. By epoch 3 they have converged. The model
has enough capacity to learn its way around its own bug.

**Slide 6 — Where the bug actually lives.** The best result in the project, and it
required changing the question.

Accuracy showed nothing, so instead: **does a review get the same answer regardless of
what else is in its batch?** It must. The review has not changed. So every test review
was scored twice — once batched only with reviews of its own length (no padding), once
padded to 256.

Arm A: zero predictions out of 25,000 change. Logits agree to six decimal places.
Arms B, C and D: between 380 and 577 reviews get a **different label** depending on
their batch-mates' lengths, with logits moving by up to 4.44.

In deployment terms: a user submits a review, and the answer depends on who else
happened to be in the queue. Same model, same text, different verdict — and it is
unreproducible, so it is the kind of bug that never gets fixed.

Arm C deserves a sentence of its own. Its attention mass on padding is **0.0%** — the
mask works perfectly. It still flips 413 predictions, because the damage is entirely
at the pooling step. That is the bug that survives a code review of the attention
function.

The last column is the practical sting: C and D score about 0.3 points *lower* when
served one review at a time than their own test number claims. They learned under
padding, so an unpadded request is unfamiliar. Quietly wrong in the lab means
optimistic in production.

**Slide 7 — Head count.** Splitting 128 numbers into 2, 4 or 8 heads changes nothing
measurable. Parameter counts are identical, so this is a clean test of structure with
size held fixed.

The interesting part is a prediction that failed. There is a known result that each
head's attention pattern can be no more complex than its slice size allows — at 8
heads that slice is 16 numbers describing relationships among 256 words, which should
be a real restriction. It was not. The explanation on offer: that restriction binds on
how *expressive* the attention pattern can be, and sentiment analysis does not need an
expressive attention pattern. The next slide shows the same thing from another angle.

**Slide 8 — Positional encoding.** The one real effect, and a correction.

Attention is **order-blind** by construction. Shuffle the words and, without position
information, the output shuffles identically — the model literally cannot tell "not
good, actually bad" from "not bad, actually good". Positional encoding fixes that by
adding a position-specific pattern to each word's vector.

On sentiment, removing it costs **0.39 points**. On the synthetic reverse-the-sequence
task, the same change takes the model from 100% to 22.6%. Same code, one flag, opposite
verdicts — and that contrast is the finding, not either number. Sentiment is mostly
about *which* words are present; reversal is nothing but order.

The correction: Review 2 reported no effect here, based on one seed for one epoch. The
gap measured was 0.12 points against a noise floor of 0.41 — an experiment with no
power to find what was there. Worth saying plainly, because an underpowered null
result looks exactly like a finding.

---

## 7. Slides 9–13: the benchmark

**Slide 9 — Why three arms.** The obvious benchmark is "mine vs PyTorch's", and it
bundles two different things together. Splitting them is the whole design.

- **Arm 1, custom.** The hand-built module. Builds the full 256 × 256 attention table
  in memory.
- **Arm 2, torch_weights.** PyTorch's module, asked to hand back the attention weights.
  Because it must return them, it has to build the same table. **Same algorithm** — so
  any speed difference here is purely better engineering.
- **Arm 3, torch_fast.** PyTorch's module, not asked for the weights. Now it is free to
  dispatch to a fused kernel that never builds the table at all. **Different
  algorithm.**

One flag, `need_weights`, is the whole switch. Arms 1 and 2 are the same mathematical
function to eight decimal places, because the weights were copied across — so a timing
difference between them cannot be a difference in what is computed.

The parameter assertion is a real trap avoided: PyTorch's encoder layer defaults its
internal hidden size to 2048 regardless of model width. At 128 that is a sixteen-fold
expansion rather than the usual four, and a benchmark that misses it is comparing a
small model to a much larger one and calling the difference a speed-up.

**Slide 10 — Four ways a GPU benchmark lies.** For this task the methodology *is* the
deliverable, because the wrong numbers here look perfectly plausible.

1. **Asynchronous timing.** The CPU tells the GPU to do something and immediately moves
   on. Wrapping a stopwatch around that measures how long it took to *ask*, not how
   long the work took. CUDA events are timestamps placed in the GPU's own queue.
2. **Measuring the first iteration.** The first run of anything on a GPU includes
   one-off setup — creating the context, allocating workspaces, auto-selecting
   algorithms. 20 warmup iterations are run and thrown away.
3. **Reporting a mean of a few runs.** 100 iterations, summarised by median and
   interquartile range. The IQR is informative in itself: at length 128 it is
   1.6–2.1 ms on a 5 ms step, which is why the arms are *not* ranked at that length.
4. **Reading memory off `nvidia-smi`.** Covered in §4 — it over-reports.

**Slide 11 — The results.** Read the speed-up column rather than the raw milliseconds.

At 128 tokens: no gap at all. At 256: 1.48×. At 512: 1.81×. At 1024: 2.11×. The gap
*opens with length*, which is the signature of a memory problem rather than an
arithmetic one. In fp16 inference at 1024 it reaches **6.99× faster on 11% of the
memory**.

The memory column is the more important one. At 1024 tokens the fused arm uses 765 MiB
against 3,767 — a fifth — for the same model giving the same answers.

The bottom-right card is the part most submissions leave out: at 128 tokens there is no
difference, and in one configuration the hand-built version is actually *faster*.
Saying so costs nothing and makes everything else credible.

**Slide 12 — Scaling.** This is the slide that turns a textbook claim into a
measurement.

Everyone can recite that attention costs O(L²) memory and that fused attention makes it
O(L). Plotting measured memory against length on a log scale turns the slope of that
line into a number you can check: 2 for the materialising arms, 1 for the fused one.
Measured: **1.81 and 0.92**.

The fourth row of the table does *not* show the split, and it stays on the slide. In
fp32 inference PyTorch takes a different internal shortcut that skips the tiled kernel,
so the fused arm scales like the others. A tidier deck would show three rows and claim
a clean result.

**Slide 13 — Where the gap comes from.** The prediction was specific, reasonable and
wrong.

The guess: PyTorch packs the three projections into one matrix multiply, so it launches
fewer operations. The profiler disagreed — matrix-multiply time is *equal* between the
arms. The packed projection does cut launches from 66 to 50, but at this model size the
saving is immeasurable.

The real cause is three full sweeps over the 512 MiB attention tensor that PyTorch
never makes:

- Applying the padding mask writes over the whole tensor — and because that operation
  is not in-place, it **first copies the entire tensor**. That copy alone is 18.6 ms.
- Dividing every score by √d_k is another full sweep. PyTorch instead scales the much
  smaller Q tensor beforehand — identical mathematics, a fraction of the memory
  touched.
- PyTorch folds the mask directly into the matrix multiply instead of as a separate
  pass.

Together, 46 ms of a 108 ms step spent moving bytes rather than computing attention.

The honest tension worth naming: part of that cost is a **guard for fully-masked rows**,
deliberately added. PyTorch has no such guard, which is exactly why it returns NaN in
that case. So the slowdown is partly the price of being more correct than the reference
implementation on an edge case — a trade, not a defect.

---

## 8. Slides 14–16: results and closing

**Slide 14 — Accuracy parity, and the baseline.** Two results, and the second shows
more judgement than the first.

Swapping in PyTorch's attention changes accuracy by less than a tenth of a point either
way. That is a check on the entire benchmark: if swapping implementations had moved
accuracy, the speed comparison would have been between two different models and worth
nothing.

One detail worth knowing before someone asks. The `torch_weights` interval is
`[−0.18, −0.00]`, which technically excludes zero — so it could be presented as "my
implementation is more accurate than PyTorch's". The deck does not, because it is 0.09
points, the third arm's interval runs through zero, and the two are the same function
to eight decimals. Resisting a flattering reading of a boundary result is the same
discipline as reporting the nulls.

Then the honest part: **TF-IDF with bigrams and logistic regression scores 90.46%. The
Transformer scores 87.76%.** A method from the 1990s, with no attention and no neural
network, trains in about a minute and wins by 2.7 points.

This is the expected outcome, not a disappointment. A 2-layer model learning its word
vectors from scratch on 25,000 reviews is competing against bag-of-words methods tuned
on this exact dataset for fifteen years. Sentiment is largely a lexical task — which
the positional-encoding result confirms independently. Transformers win here when they
arrive pretrained; fine-tuned BERT exceeds 94%.

The reason the baseline was run in week one rather than at the end: without it, 87.76%
is just a number with no way to tell a working model from a broken one.

**Slide 15 — Five predictions that failed.** The common thread is that each prediction
was *written down beforehand*, which is the only reason the failure was visible. A
report written after the fact would have quietly become whatever the data showed, and
would have read as a series of confirmations.

The five, in one line each:

1. The copy task was predicted to produce a clean diagonal attention map. It was
   diffuse — at 100% accuracy. The model routes each word to its own output position
   without consulting attention at all. **A model can score perfectly with attention
   that learned nothing.**
2. The padding mask was predicted to be the clearest accuracy effect. It was none at
   all. The damage was in determinism.
3. The speed gap was predicted to come from the packed projection. It came from
   elementwise passes.
4. The model-to-baseline gap was predicted to transfer between dataset splits. It did
   not — 1.6 points on one, 2.7 on the other.
5. A published claim about gradient behaviour in deep stacks half-replicated: the
   magnitude held at 2.4×, the depth pattern did not appear.

**Slide 16 — The closing claim.** One sentence: the reason any of these numbers mean
anything is that **correctness was established before measurement began**.

Done in the other order — ablate, benchmark, then check correctness — every number
would have been measuring an unknown mixture of real effect and bug, with no way to
separate them afterwards.

The limits are stated rather than waited for: one GPU, so the milliseconds belong to a
4070; three epochs, so the padding convergence result is about that budget; five seeds,
so effects under about 0.2 points stay invisible. The two experiments specified but not
run are both ones that can be described precisely, which is the difference between a
gap and an excuse.

---

## 9. Three sentences to have ready

If the panel only has time for one question each, these are the answers worth having
word-perfect.

**"What did you actually find?"**

> That a padding bug which costs no accuracy at all still makes one review in 43 get a
> different answer depending on which other reviews share its batch. Accuracy was the
> wrong instrument, and finding that out meant changing the measurement rather than
> reporting a null.

**"Why is your implementation slower than PyTorch's?"**

> Not for the reason I predicted. The matrix multiplications take the same time.
> PyTorch makes three fewer full passes over the 256 × 256 attention tensor — it
> pre-scales the queries instead of the scores, folds the mask into the multiply, and
> has no guard for fully-masked rows. That last one is why it returns NaN there and I
> do not, so part of my slowdown is the price of being more correct.

**"Is any of this reliable?"**

> Every arm ran five seeds, paired by seed, with the noise floor computed before
> anything ran: ±0.41 points on a 25,000-review test set. Ten of eleven ablation arms
> came back null and are reported as null. The base configuration appears in four
> groups under four names and agrees with itself to 0.01 points, which is how I know
> the harness is not leaking state.

### If you only remember one thing from each half

**Task 4:** accuracy is not the only way a model can be wrong, and choosing the wrong
instrument produces a confident null result.

**Task 5:** the speed difference was not in the mathematics — it was in how many times
each implementation hauls a 512 MiB tensor across memory.
