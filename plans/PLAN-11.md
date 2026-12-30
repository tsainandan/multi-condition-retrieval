# Plan 11: an embedding model that stores facts, tiny version first

Status: **approved on 2026-12-27, stopped at step 3 on 2026-12-28.** No difficulty setting fits (section 11). The changed rule in section 12 was approved the same day, and two more tries didn't fit either (section 13). **Storing facts wasn't tested.**

## 1. The question

An embedding model turns text into lists of numbers, called vectors, and a search compares those. Today's models store what a text **says**. A search with conditions asks what is **true** about it.

**If a model stores one vector per fact instead of one per word, does it get "not" and unstated facts right more often?**

We find out in a tiny made-up world first, because there we know every right answer and a training run takes minutes. Only if it clearly works there would we build it on LateOn, our real search model.

## 2. Why this, and not something else

| What we saw | Where |
|---|---|
| **"Not" is ignored.** With made-up sentences, our trained LateOn picks the wanted book over the unwanted kind only 50% of the time, like a coin toss. The published LateOn gets 0% | [Log](../EXPERIMENTS.md), entry 23 |
| **Unstated facts get missed.** "She tells the story of two families in Lima" fits "novels set in Peru, written by women", but usually loses to a book that repeats the search's words and has a male author | Entry 23 |
| **Merging word vectors into fewer ones failed.** Even 128 per document weren't enough. But that model was never trained to write facts | [PLAN-4.md](PLAN-4.md), section 8 |

**A check on real documents supports only half of this.** I compared the correct documents we find, the correct ones we miss, and the wrong ones we show, in the top 100 of trained LateOn on development searches:

| Searches | Correct, found | Correct, missed | Wrong, but shown |
|---|---|---|---|
| One condition (116) | 68% | **53%** | 50% |
| **AND** (243) | 60% | **48%** | 48% |
| OR (429) | 55% | **40%** | 39% |
| Contains NOT (380) | 51% | **42%** | 46% |

The numbers are the share of the search's own words that also appear in the document. Only searches with documents in all three groups count.

- **Confirmed:** the correct documents we miss repeat fewer of the search's words than the ones we find.
- **Not confirmed:** on AND searches, the wrong documents we show don't repeat more words than the correct ones we miss. So there, loud documents don't push out quiet ones. The model just can't tell which quiet document is right. Only on NOT searches are the wrong ones clearly louder (by 4.5 points, 3.3 to 5.6), and those words include the unwanted condition.

So in the made-up world, wrong books state their facts just as quietly as right ones. Otherwise the test would be too easy.

## 3. Has someone done this already?

I found no one who combines all three parts, but I may have missed something.

| Work | What it has | What is missing |
|---|---|---|
| [ConstBERT](https://arxiv.org/html/2504.01818) | A fixed 32 vectors per document, almost as good as one per word on its main test | Nothing makes a vector hold a fact. No AND or NOT |
| [MVR](https://arxiv.org/abs/2203.08372) | 8 vectors per document, each a different "view" | The same |
| [NSFL](https://arxiv.org/abs/2604.10604) | AND and NOT rules, added to finished models | One vector per document, and nothing is trained |
| [Signed MaxSim](https://arxiv.org/html/2607.05803) | Plus and minus weights for the search's words, so NOT works | Vectors for words, not facts. As far as I can tell, tested on made-up data only |
| [CQG-MBQA](https://arxiv.org/abs/2410.03435) | Each number in the vector answers a yes/no question about the text | The same questions for every text, and no AND or NOT |

[ImpliRet](https://arxiv.org/html/2506.14407v3) shows that the weakness is a general one: search models do badly when a fact is only implied.

## 4. The made-up world

**Books.** A script writes 25,000 short texts of about 100 words: 20,000 for training and 5,000 for testing. Each book has six facts: a place, a kind, a period, the author's gender and two themes. There are about 100 different facts.

**Each fact is said plainly or quietly:**

| Fact | Plainly | Quietly |
|---|---|---|
| Set in Peru | "The story is set in Peru." | "Two families share a house in Lima." |
| Written by a woman | "The author is a woman." | "She wrote it in one winter." |
| Crime novel | "It is a crime novel." | "A detective follows the killer." |

**Each text also has misleading sentences,** such as "The publisher has an office in Norway" or "Critics said it is nothing like a spy novel".

**Searches** have the same four types as QUEST: one condition, AND, OR and NOT. The 1,500 test searches use new books and new combinations.

**One fact in five is never used in a training search or lesson.** Real searches always ask for things a model wasn't trained on, so this shows whether it can handle them. Books always state these facts plainly, because nothing in this world could teach the model that Lima is in a country it was never asked about.

## 5. The designs

Three changes, each switched on or off, make **eight designs**. That shows which change does the work.

| Change | Off (as LateOn does it) | On (the new idea) |
|---|---|---|
| **1. Storage** | One vector per word | **12 vectors per book**, which the model learns to write. That's twice the number of facts, and about a tenth of the words |
| **2. Scoring** | Each word of the search takes its best match, and the matches are added up | **The search becomes a few conditions,** each "must be true" or "must not be true". A book scores well only if every condition fits. An OR counts as one condition: "Peru or Chile" |
| **3. Lessons** | Learns from searches with right and wrong books | **Also learns from single facts:** "set in Peru" with books where that is true or false, as Wikipedia's categories could teach it |

- **All three off** is today's way. **All three on** is the full idea.
- All eight see the same training searches. Many of the wrong books break only one condition.
- No design is told which vector should hold which fact, or which words of a search belong to "not".
- **Two extra models for comparison:** one vector per book, and a tiny reranker that reads the search and the book together. The reranker shows how much can be learned at all.

## 6. Steps

1. **Write the world and the scoring code,** with tests on small examples worked out by hand. I'll save 20 books and 20 searches in a file, so you can read them.
2. **Small run:** 300 books and 20 searches through every design. Two checks: a search that knows all facts must score 100%, and a model trained on shuffled answers must score no better than chance.
3. **Set the difficulty,** using only today's way and the tiny reranker, on practice books and searches that are used for nothing else. At most five settings. Today's way must score between 30% and 75% on both deciding scores, and the reranker at least 15 points more. If no setting does that, I stop and tell you.
4. **Train all ten models three times,** each time with a different random start.
5. **Look inside.** For a few books, print what each of the 12 vectors responds to, so we can see whether they hold facts.
6. **Write up,** whatever comes out.

## 7. Rules

Fixed by approval, before any score.

**Score:** if N books are correct, the share of them among the first N results. 100% is perfect. There are two **deciding scores**:

- **"Not" score:** all test searches with NOT.
- **Quiet score:** in the AND and NOT searches, only the correct books that state at least one wanted condition quietly.

**The opponent** is the best of the four designs that store words: the one with the highest average of the two deciding scores. So the new idea has to beat word storage at its best, not just today's way. If the opponent already scores above 90%, the new idea can't win by 10 points, and then storing facts isn't needed.

| Question | Rule |
|---|---|
| **1. Does storing facts win?** (decides) | The full idea beats the opponent by at least 10 points on **both** deciding scores, with the whole 95% interval above 0 (over the test searches, averaged over the three repeats), and is ahead in each repeat |
| **2. Does it do no harm?** | It loses at most 3 points on each of these: one condition, AND, OR, and searches with a fact it was never trained on |

**What happens next:**

| Result | Next step |
|---|---|
| **Both rules pass** | I write a plan to build it on LateOn |
| **Rule 1 passes, rule 2 fails** | We look at what breaks and decide together |
| **Rule 1 fails, but the new scoring or the lessons gain at least 10 points on both deciding scores for models that store words** | Storing facts is dropped. I suggest adding only that change to LateOn, which is a much smaller step |
| **Nothing helps** | We stop this direction |

**My guesses:**

- **Rule 1 passes: 30%.** The strongest opponent gets the new scoring and the lessons too, and one vector per word can also learn that Lima means Peru.
- **The new scoring or the lessons clearly help word storage: 60%.**
- **A breakthrough on real documents in the end: a bit under 1 in 10.**

## 8. What a pass would and wouldn't mean

**It would show** that the idea can work when every answer is known. **It wouldn't show** that it works on real text. The sentences come from patterns, there are only about 100 facts, and nobody has to know that Lima is in Peru, because training shows it.

**The goal on real documents stays the same:** the search alone finds as much as LateOn and the reranker together do today when the reranker reads 300 documents. On development AND searches, that means going from 48.4% to 55.8%.

**The biggest risk after a pass is the lessons.** Training our reranker on 5,000 extra searches with one condition each barely helped it ([PLAN-9.md](PLAN-9.md), section 8).

## 9. Cost

| Part | GPU-hours |
|---|---|
| Setting the difficulty: up to five settings, two models each | up to 1.7 |
| Ten models, three times each, about 10 minutes per run | about 5 |
| **Total** | **about 7 at most** |

Measured on this laptop with random words: 5,000 training steps take 2.8 minutes for a model with 0.8 million numbers, and 9 minutes for one with 4 million. I'd use the larger one only if the whole plan still fits in 7 hours.

It fits in one night, can continue after a stop, and needs less than 1 GB of disk. Nothing is downloaded.

## 10. What approval covers

Steps 1 to 6, for at most 7 GPU-hours.

**Not covered:** changing or training LateOn, using Wikipedia's categories, any run on the test sets of QUEST, ProSearch or LIMIT+, and publishing anything.

## 11. What happened

Steps 1 and 2 are done. **Step 3 failed: none of the five settings fits, so the rule says stop.** The ten models weren't trained, and nothing is known yet about storing facts. Numbers and details are in [EXPERIMENTS.md](../EXPERIMENTS.md), entry 25.

- **The tiny reranker was a bad yardstick.** It starts from today's way's model and missed the same facts, so it couldn't show how much room there is.
- **Quiet facts aren't hard for today's way.** Once training shows what the hints mean, it finds them. That speaks against storing facts.
- **"Not" is hard for today's way:** 55 to 71% in all five tries, leaving out searches about the author's gender. The one reranker that learned it got 100%.

**Where the run differs from the plan:**

- The reranker starts from the trained model of today's way, plus two new layers. From scratch it learned almost nothing.
- Models see how far apart two words are, not their place in the text. Without this, today's way learned badly.
- The new scoring starts with its limits at the average match, and they learn 30 times faster. I chose this by training error only.
- Wrong training books break each condition of a search equally often, since try 2.
- Searches for one condition, OR and NOT may come back in training in other words. Test searches never do.
- The author's gender is never the unwanted fact, since try 4, and every vector has fewer numbers.

## 12. Proposal: replace the yardstick, then run the test (approved on 2026-12-28)

**This changes a rule after seeing results,** so it needs a new approval. It can't favour the new designs, because none of them was scored on practice searches.

| | Rule until now | Proposed |
|---|---|---|
| Today's way | 30 to 75% on "not" and on quiet facts | The same |
| Is there room above it? | Reranker at least 15 points better | Dropped: a search that knows every fact scores 100% by design |
| Did it learn the facts? | Not checked | New: a search for a single fact finds at least 90%, on average for each of the five kinds of facts |

- **At most three more tries,** with today's way only, about 0.1 GPU-hours each. The first uses 7 numbers per vector. If none fits, the tiny world is finished for good.
- **Then steps 4 to 6 as planned,** with the rules of section 7 unchanged. The reranker is trained too, for comparison only.
- **Cost:** about 4.2 GPU-hours, so about 6.8 of the 7 already approved.
- **My guesses now:** rule 1 passes with 15% instead of 30%, because quiet facts turned out to be easy. New scoring or lessons help today's way with "not": still about 60%.
- **What it can't show:** AND searches are easy in this world, and real ones aren't. Even a pass says little about AND, which decides this project.

## 13. What the new yardstick showed

**Two of the three tries were used, and neither fits.** Numbers are in [EXPERIMENTS.md](../EXPERIMENTS.md), entry 26.

- **7 numbers per vector:** today's way forgets the author's gender and the periods.
- **8 numbers and twisted sentences:** it learns everything and gets too good on quiet facts, 83.4%.

**The last try wasn't used.** Once today's way knows the single facts, AND searches and quiet facts are nearly solved. The rule asks for both, knowing the facts and struggling with quiet ones, and that almost never happens together.

**What we learned:** in this world, today's way has no problem that storing facts would solve. Its only weak spot is "not", where nearly all of its wrong books have the unwanted fact. That is a matter of scoring, and [PLAN-12.md](PLAN-12.md) tested it on real searches. It failed there: real documents don't behave like this world.
