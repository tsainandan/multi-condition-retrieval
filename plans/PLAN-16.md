# Plan 16: store what a document doesn't say

Status: **finished and failed on 2026-12-29.** It stopped after exam B, as the rules say: AND searches changed by -0.4 points, and the rule asked for 3 (section 11).

## 1. The idea

**Every document gets a few extra vectors for words it does not contain.** Today a document is stored as one vector for each word piece it says, about 306 on average. This plan adds 16 **silent vectors**: guesses at what the document means but leaves out. A page about a tree from Kenya would also get a vector close to "East Africa".

**The collection teaches this itself.** Take a document that does say "East Africa". Delete those words. Then train the silent vectors until a search for "East Africa" finds the document anyway. Any word in any document can be deleted, so there are millions of free exercises, and each has a known answer. No example searches, no labels, no LLM and no Wikipedia categories are needed.

The search itself doesn't change. Each word of the search still takes its best match in the document. It can now also find it among the silent vectors.

This follows the owner's idea that the problem lies in how documents are stored. Section 2 shows how right that is.

## 2. Where it comes from: our own failures

All of this was measured on development searches, mostly the 484 that join conditions with "and" (AND). The labels weren't checked by hand.

**Most correct documents leave something unsaid.** A condition counts as said if its key words are in the text. "Found" means in the first 100 results of our best search:

| Correct documents, AND | Share of them | Found |
|---|---|---|
| Say every condition | 9.8% | **94.2%** |
| Say every condition, but partly after the point where the models stop reading | 4.6% | 63.5% |
| Leave one condition unsaid | 39.8% | 62.8% |
| Leave two or three unsaid | 45.8% | **31.5%** |

**It is the cause, not a coincidence.** I changed the texts of correct documents and searched again with test J's model alone:

| Change to a correct document, AND | Found before | Found after |
|---|---|---|
| Says everything: delete the key words | 88.4% | **15.2%** |
| Says everything: delete as many other words | 88.4% | 88.4% |
| One condition unsaid: write it in | 57.2% | **92.9%** |
| One condition unsaid: write in one from another search | 57.2% | 50.4% |

**So combining conditions is almost solved, and has been all along.** If every correct document said what it means, today's search alone would find 95.9% instead of 48.4%. That uses the correct answers, so it is an upper limit, not a method.

**How good would the guesses have to be?** Here I treated wrong documents harshly: each of the first 1,000 is written up as if it met all conditions but one. The numbers are recall@100 on AND, and today's is 48.4%:

| True conditions that get written | No false ones | 3% of wrong documents get a false one | 10% |
|---|---|---|---|
| All | 94.4% | 93.8% | 82.0% |
| Three quarters | 62.0% | 60.0% | 53.6% |
| Half | 43.0% | 40.9% | 34.4% |

So the guesses must be **thorough first, precise second**. Real wrong documents rarely meet all conditions but one, so the real bar should be lower than this table says.

**Four simple ways don't work:**

| Tried | Result |
|---|---|
| Write the bigger group into the text: decade and century, region and continent | -3.5 points on AND (-6.8 to -0.5), in a sixteenth of the documents |
| Copy from similar documents: do the 30 nearest say it? | At least 10% of them do for 35% of the correct documents, but also for 26% of the wrong ones |
| Tune the search words on documents with the words deleted | +2.3 points in telling correct from wrong (-0.8 to +5.5), could be chance |
| Let a person say yes or no while reading, and learn from it | at most +0.7 points over all searches |

The first one also shows why the guesses should be **stored apart**. Words written into the text blur its other vectors, and the wrong condition cost 7 points that way. An extra vector leaves the others as they are.

## 3. How new is it?

The idea comes from our own numbers, not from a paper. But I can't promise that nobody had it, and its relatives are well known:

| Relative | What is different here |
|---|---|
| [Doc2query](https://arxiv.org/abs/1904.08375), 2019: writes searches into each document that it might answer | Learns from pairs of searches and correct documents. Writes text, not vectors |
| [SPLADE](https://arxiv.org/abs/2107.05720), 2021: stores weights for words a document doesn't contain | Learns from pairs too. One weight per dictionary word |
| [ColBERT](https://arxiv.org/abs/2004.12832), 2020: adds blank words to the **search**, which learn to stand for related words | On the search side, and not trained by deleting |
| Training with hidden words, as in most language models | They guess the word. Here the document has to be found by it |

In a short search I found nobody who stores vectors for deleted words. If it works, that needs a proper search of the literature before we claim anything.

## 4. What speaks against it

- **Deleted isn't the same as unsaid.** A text that lost the word "Kenya" may still say "Nairobi". An author who never thought of "East Africa" may leave fewer traces.
- **Practice on other searches didn't help before.** In [PLAN-13.md](PLAN-13.md), 5,000 extra searches changed AND by -0.1 points. The differences here: many more exercises, each about something unsaid, wrong examples that aren't too easy, and the old vectors stay untouched.
- **The collection must know the words.** In 213 of 276 cases of an unsaid condition I looked at (77%, without years), at least 40 of 60,000 documents say it. The rest can hardly be learned this way.
- **The deleting check in the table above was inconclusive.** It only moved the search words, though, and not the documents.
- **One set of silent vectors has to fit three models.** They are trained for the words of LateOn as published, but used with test J's three models. The same word of a search gets a similarity of 0.96 between them. That sounds high, but two neighbouring words reach 0.88. Exam B uses test J's models, so it would show if this is too far apart.
- **Unknown truths.** A wrong example may in fact mean the word without saying it.

## 5. Steps

**One training serves everything.** It needs no QUEST searches, so nothing can leak between the three parts of our test. It starts from LateOn as published. Today's models and their 25 GB of vectors stay as they are.

**Stage 1: can it learn to fill gaps?**

1. Code and tests, then a small run: 20 searches and a few hundred documents.
2. **Exercises:** names, places, times and other words that at least 20 documents say, one to three per document. Every document in a step has a gap, so a gap itself gives nothing away. Half of the wrong examples are similar documents that don't say the word.
3. **Training:** a copy of LateOn learns the 16 silent vectors, on about 100,000 documents. The search side is frozen.
4. **Exam A, without QUEST:** 2,000 documents never used in training. How often is a document found by a word before it is deleted, after, and after with silent vectors?

**Stage 2: does it help real searches?**

5. **Exam B:** the 643 QUEST searches kept aside, in a random eighth of all documents. It shows AND on its own, and documents that leave something unsaid on their own.

**Stage 3: the real test**

6. Store the silent vectors of all documents: about 1.3 GB, next to 25.
7. The 1,620 development searches, with test J's models plus silent vectors. Then today's reranker reads the first 300.
8. **If rule 1 passes:** the same training without deleting anything, checked on exam B. It shows whether deleting is what matters, or just having 16 more vectors.
9. Write up, whatever comes out.

## 6. Rules

Fixed by approval, before any score. "Surely" means the whole 95% interval.

| Question | Rule |
|---|---|
| **Stop after exam A?** | If silent vectors win back less than a quarter of what deleting costs |
| **Stop after exam B?** | If AND gains less than 3 points |
| **1. Does it find more on AND searches?** (decides) | At least 5 points more than 48.4%, and surely more than 0 |
| **2. Is the whole search better?** | With the reranker, at least 3 points more than 55.8% on AND, and surely more than 0 |
| **3. Does it do no harm?** | No type of search surely loses |

I also report whether the gain comes from documents that leave something unsaid, as it should.

| Result | Next step |
|---|---|
| **All pass** | A new way to store documents that needs no example searches. I suggest a proper search of the literature, then one test-set run |
| **1 passes, 2 fails** | Useful for searching without a reranker. We decide together |
| **1 fails, or it stops early** | The finding in section 2 still stands and is the article's main point. The other way to fill the gaps is a language model that writes them, which is closer to what others do |

**My guesses:** exam A passes with 60%, exam B with 30%, rule 1 with 15%, rule 2 with 10%. Those are long odds. What makes it worth trying is the size of the prize: up to 47 points, against the 2 to 5 that our last plans asked for.

## 7. Cost

| Part | GPU-hours | Total so far |
|---|---|---|
| Small run and exercises | about 0.4 | 0.4 |
| Training | about 1.0 | 1.4 |
| Exam A | about 0.1 | **1.5, end of stage 1** |
| Exam B | about 0.4 | **1.9, end of stage 2** |
| Storing silent vectors | about 0.8 | 2.7 |
| Development searches, three parts | about 1.2 | 3.9 |
| Reranker | about 0.3 | 4.2 |
| Training without deleting, and exam B | about 1.4 | **about 5.6** |

Storing and the reranker are based on earlier runs, the rest are estimates. It needs about 5 GB of disk and can continue after a stop. The laptop must stay plugged in, with the lid open.

## 8. Limits

- **It isn't independent proof.** I chose this test after many looks at the same development searches.
- **"Says a condition" is a simple word check.** It accepts other endings of a word, but no other wording.
- **16 vectors and 100,000 documents are guesses.** I would fix them before the training and not tune them.
- **The text after the first 512 word pieces stays unread.** 4.6% of the correct AND documents say a condition only there. Reading further is a separate, ordinary improvement.
- The labels weren't checked by hand.

## 9. What approval covers

Stages 1 to 3, for at most 7 GPU-hours, with the two stops above.

**Not covered:** a test-set run, changing the tool, a language model, Wikipedia's categories, and publishing anything.

The checks in section 2 come from `unsaid.py`, `cause.py`, `writer_needed.py`, `ladders.py`, `neighbours.py`, `ask_back.py` and `same_words.py` in `scripts/planning/`. Their results are in `results/plan16-*.json`.

## 10. Details fixed while writing the code

All fixed on 2026-12-28 before any score, except in the small run that checked the code. They are in `configs/silent.yaml`.

- **Which words are deleted:** single words and names of two or three words that at least 4 of 60,000 random documents use, about 20 of all. Filler such as "however" is left out. Documents come in groups of 16 similar ones. A word is more likely to be picked if many of the other 15 say it, but not all, and few documents elsewhere do. That favours words such as "Sumatra", "documentary" or "montane" over "including". I changed this twice after reading examples, never after a score.
- **Deleting takes every form of a word,** so "Kenyan" goes along with "Kenya".
- **What a search asks for:** one deleted word or name, often with one or two words that the document still says. So it looks like an AND search with one condition unsaid.
- **Wrong documents** are the other 31 of a step. Those that really say the deleted word don't count.
- **What is trained:** each search should find its document by everything stored, and also by the silent vectors alone. The first makes them fit the old vectors, the second keeps them from staying silent for good.
- **How the silent vectors start:** as the model's own sign for a missing word, 16 times, with a little noise.
- **Exam A:** a document counts as found if fewer than 100 documents that don't say the word would be above it, guessed from an eighth of all documents.
- **Fewer different documents than planned:** groups overlap, so the 100,000 places hold about 79,000 different documents.
- **Slower than planned:** the training took 1.6 hours instead of 1. Without a mode that saves memory, 32 documents filled the graphics card and ran slower still.

## 11. Results (2026-12-29)

**The silent vectors learned the topic of a document, not the facts it leaves out.** Real searches gained nothing, and the run stopped by itself after exam B.

| Question | Asked for | Result |
|---|---|---|
| Exam A: how much of the damage of deleting is won back? | at least 25% | **32.5%, passed** |
| Exam B: gain on AND searches | at least 3 points | **-0.4 (-0.9 to 0.0), failed** |
| Rules 1 to 3 | | not tested, because it stopped |

**Exam A,** 1,999 documents never used in training. Found by one deleted word, often together with words still said:

| Document | Found |
|---|---|
| Nothing deleted | 51.6% |
| Word deleted | 23.8% |
| Word deleted, with silent vectors | **32.8%** |
| Nothing deleted, with silent vectors | 40.7% |

The last line is a warning that my rule didn't cover: the silent vectors also cost 10.9 points for words that the document does say.

**Exam B,** the searches kept aside, with test J's models:

| Searches | Number | Today | With silent vectors | Gain |
|---|---|---|---|---|
| **AND** | 262 | 31.6 | 31.3 | **-0.4 (-0.9 to 0.0)** |
| One condition | 59 | 77.5 | 78.0 | +0.5 (-1.1 to +2.6) |
| OR | 66 | 63.4 | 63.7 | +0.3 (-0.5 to +1.3) |
| NOT | 256 | 27.6 | 27.6 | +0.1 (-0.2 to +0.3) |

Correct AND documents that leave two or more conditions unsaid were found in 17.3% of cases instead of 18.1%. They were the whole point.

**Why it failed** (`scripts/planning/silent_why.py`, looked up afterwards):

- **The exam itself works.** When the correct documents get vectors that really hold their unsaid conditions, AND jumps from 31.6 to 82.9. This uses the correct answers.
- **They know the topic.** Asked for an unsaid condition, a correct document beats 94% of all documents that don't say it either.
- **They don't know the fact.** Against the wrong documents that the search ranks first, it wins 49% of the time. That is a coin toss, and those are the documents it has to beat. They were picked for ranking high, and some of them may really meet the condition, so the true figure may be a little better.
- **The search side isn't the reason.** With LateOn as published, which the silent vectors were trained with, AND changes by -1.3 (-3.1 to +0.5).
- **The 16 vectors of a document are 96% alike.** They started almost the same and stayed close.

**What I take from it:** a document about a film can hint that it is a drama. It can't tell where its director was born. If that isn't in the text, no way of storing the text brings it back. This is my reading. The test shows it for one small model and one training, not for every way of filling gaps.

**Correction, later on 2026-12-29:** this sounds as if the text rarely holds the answer. People who rated these documents for QUEST often disagree: 54% of the rated AND documents that leave a condition unsaid count as complete evidence for the search ([PLAN-17.md](PLAN-17.md), section 2). So a careful reader can often work it out, and the silent vectors didn't.

**My mistake in the plan:** exam A compared with random documents, which knowing the topic is enough to beat. Exam A should have used the wrong documents near the top. That would probably have stopped the plan earlier.

**Limits:** exam B uses 643 searches, but only 451 different ones, because some are asked with two of the three models. The intervals are therefore a little too narrow. AND searches score lower here than in the full test (31.6 against 48.4), mostly because these are harder ones: the full search finds 37.2 on the same searches.

**Cost:** about 2.4 GPU-hours of the 7 approved, 99 in total.
