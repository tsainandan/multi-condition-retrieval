# Components plan: how many pieces of meaning does a document need?

Status: **test K is finished and failed its main rule** (section 8). The owner approved it on 2026-12-25. Test L (section 6) isn't approved, and was planned only for the case that K passes.
Results so far: [REPORT.md](../REPORT.md). Earlier plan: [PLAN-3.md](PLAN-3.md), whose section 13 holds the idea. Rules: [BRIEF.md](../BRIEF.md).

## 1. The idea, and what this plan tests

The owner's idea: one vector (a list of numbers that stands for a text's meaning) is one point in space. A document that says many things gets a blurred point. So break it into components, store them linked together in a graph, and search the components.

| Part of the idea | Where it is tested |
|---|---|
| One vector blurs a document | **Test K**, this plan: 1 component against more |
| Break a document into components | **Test K:** how many are needed, and how to form them |
| Link components in a graph, shared between documents | Test L, outlined in section 6. Needs its own approval |
| A new database to store it | Last, only if K and L work. A database makes a good method fast; it doesn't find more |

**What test K can't do: beat our 56%.** Merging vectors removes information, so the best realistic outcome is losing very little. We need K first because a graph with 300 components per document would be very hard to build and link. One with 32 or fewer is practical. *(Correction after the test: that was wrong. See section 8.)*

## 2. How test K works

LateOn, the model we trained, stores one vector for each word piece (a word or part of a word). That is 306 per document on average, 99.6 million in total.

1. For each document, merge vectors that are close in meaning into groups. Each group's average becomes one **component**.
2. Search exactly as before, but over the components.
3. Repeat with 1, 2, 4, 8, 16, 32, 64 and 128 components per document. See where recall@100 (the share of correct documents in the top 100) starts to fall.

**Four ways to form the groups**, so that we learn why it works or doesn't:

| Way | Groups are | What it tells us |
|---|---|---|
| **Meaning** (decides) | Vectors that are close to each other | Whether the idea works |
| **Order** (control) | Neighbouring words, cut into equal stretches | If this does as well, a component is just a passage |
| **Random** (control) | Any words, mixed | If this does as well, the grouping carries no meaning |
| **Length** | By meaning, but longer documents get more components. Same total | Whether documents that say more need more |

## 3. What others found

| Work | Finding | How ours differs |
|---|---|---|
| [Token pooling](https://arxiv.org/abs/2409.14683), 2024 | Merging by meaning into half as many vectors cost nothing. A quarter cost 3% of the score, and a sixth cost 10%. Merging by order was worse | We go further, to about a tenth and below |
| [A 2026 comparison](https://arxiv.org/abs/2603.22434) | At about 38 vectors per document, merging by meaning kept 98.1% of recall@100 on average over six datasets | Those documents are shorter: about 190 vectors, against our 306 |
| [ConstBERT](https://arxiv.org/abs/2504.01818), 2025 | A model trained to write exactly 32 vectors per passage nearly matched one per word piece: 39.0 against 40.0 on its main score | We train nothing here |

So merging itself is not new. We found no test of it on searches with several conditions, after a short look. Such searches may suffer more, because each condition can depend on a different small detail.

## 4. Rules, fixed by approval

Measured on the 484 development AND queries, against the same trained model without merging (48.4%). Each query is scored by the model that never saw its conditions, as in test J. **The test set isn't used.**

| Question | Rule |
|---|---|
| **1. Are 32 components enough?** (decides) | Yes, if the whole 95% interval of the loss is smaller than 3 points. If 32 passes, try 16, then 8 and so on, and stop at the first failure |
| **2. Is meaning the right way to group?** | Yes, if it beats both order and random at 32 components, with both intervals above zero |

Three points is the size of gain that every earlier test had to reach, so a loss that small counts as "about the same".

| Outcome | What it means | What I would recommend |
|---|---|---|
| Both yes | A document can be stored as a few components of meaning | Test L |
| 1 yes, 2 no | Components are little more than passages | Use merging to save space. No graph |
| 1 no | Merging loses details that searches need | Stop, or consider training a model to write components. That would be a new plan |

**Also reported, but not deciding:** every query type, 2 and 3 conditions, recall@20 and @1,000, the length way, sizes 64 and 128, and the four groups of document length from PLAN-3.md, section 13. If blurring is the problem, longer documents should need more components.

## 5. Exact details, fixed before any score

- **Vectors:** the three stored indexes of test J (`indexes/full/trained-0`, `-1`, `-2`). Nothing is embedded again.
- **Merging by meaning:** Ward's method, which keeps joining the two groups whose merger blurs them least. It is the method the 2024 paper found best. One run per document gives all eight sizes.
- **A component** is the average of its group's vectors, scaled back to length 1. A document with fewer vectors than the size keeps all of them.
- **Length way:** a document gets components in proportion to its number of vectors, at least 1. Before rounding, the average equals the size it is compared with.
- **Search:** unchanged. Each word piece of the query takes its best match among a document's components, and those are added up. It covers all 325,427 documents.
- **Seed 0. Nothing is tuned.**

**Order of work**

1. Write the code with small hand-worked tests, such as a document with 4 vectors merged into 2.
2. Pilot: 20 queries, 500 documents. It only shows that everything runs.
3. Check: with no merging, the new code must give exactly test J's saved results.
4. Full run, one index at a time. It can be stopped and continued.
5. Check a sample with separate code, then write it up, whichever way it goes.

**Cost**

| Step | Time |
|---|---|
| Merging, on 4 processor cores | about 14 minutes per index, measured on 3,000 documents |
| Searching, on the GPU | about 8 minutes per index, estimated from the last run's search |
| **All three indexes, with reading and checks** | **about 1.5 hours, under 1 GPU-hour** |

About 32 of the 45 GPU-hours are used. Only scores are saved, so it needs almost no disk space.

**My guess, to check later:** 32 components lose 1 to 5 points on AND queries, so passing is about as likely as failing. Meaning beats order and random. One component does far worse than all of them.

## 6. If it passes: test L, shared components

An outline only. Its details would be fixed after K and need their own approval.

1. Collect the components of all documents and find a set of **shared points**, for example 65,536 of them.
2. Link every component to its nearest shared point. A document becomes a short list of links, and two documents that say the same thing link to the same point. That is the graph.
3. Measure how much recall survives when only the links are stored.
4. Then ask the real question: can AND, OR and NOT be answered by following links?

- **Why it is attractive:** at 32 components, merging alone takes the index from 25 GB to about 2.7 GB. Storing only links would take tens of megabytes.
- **What is known:** search engines for this kind of model already use shared points for speed. In [one of them](https://arxiv.org/abs/2205.09707), searching by shared points alone and keeping ten times as many results still caught over 99% of the full search's best ones. We found no work that uses them to answer conditions on QUEST.
- **The main risk:** one condition alone matches thousands of documents. That is why splitting queries failed before (REPORT.md), and links don't remove that problem by themselves.

## 7. What needs approval

Test K as described: the code, the pilot and the full run on development queries, for up to 1 GPU-hour. Not test L, not a new database, and no use of the test set.

## 8. Result of test K

| Question | Result | Verdict |
|---|---|---|
| **1. Are 32 components enough?** | AND queries lose 19.4 points (16.7 to 22.2). The limit was 3 | **No.** Not even 128 are |
| **2. Is meaning the right way to group?** | It beats word order by 16.7 points and random groups by 23.8 | **Yes** |

- **The first half of the idea holds.** Blurring is real: the fewer components, the more is lost, all the way from 128 to 1. Grouping by meaning is by far the best way we tried, and longer documents do need more components.
- **The second half doesn't, in this form.** Averaging the vectors of a finished model loses the small details that searches depend on.
- **What it doesn't show:** that no model could write a few good components. Ours was never trained to.

Details are in [EXPERIMENTS.md](../EXPERIMENTS.md), section 13.

### A correction to section 1

I wrote that a graph with 300 components per document would be very hard to build. That was wrong. If each word vector is only linked to its nearest shared point, a link takes 2 bytes. All 99.6 million links would fit in about 200 MB. So shared components can be tested **without** merging inside documents first.

### What could come next. Nothing here is approved

About 12 of the 45 GPU-hours are left.

| Option | Why | Risk |
|---|---|---|
| **Train the reranker** on QUEST | The most room to find more. On development AND queries, the top 1,000 holds 79% of the correct documents and the top 100 holds 48% | Slow. The untrained reranker no longer helps |
| **Shared points without merging** | Closest to the owner's idea: a graph where documents that say the same thing link to the same points | It loses detail too, so it can't beat 56% by itself. One condition alone still matches thousands of documents |
| **Train a model to write components** | The direct answer to test K | The largest step, and it may not fit in 12 hours |
| **A second dataset** | Shows whether the trained model helps anywhere but QUEST | It may not |

The plan's own rule for this outcome was to stop, or to consider training a model to write components. **I recommend stopping merging here and training the reranker next,** because it is the only option aimed at finding more. Shared points stay the next step for the components idea.
