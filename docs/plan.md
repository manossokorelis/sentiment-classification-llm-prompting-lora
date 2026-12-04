# Project 3 plan: sentiment classification with LLMs

Task: IMDB movie reviews, *negative* or *positive*, the same data and the same 5 folds (seed 0) as
[project 1](../../sentiment-classification-bpe-logcounts-mlp) (bpe-logcounts-mlp, 88.2%) and
[project 2](../../sentiment-classification-embeddings-lstm) (LSTM, 89.2% CV, 90.4% test).
Every setting below is run on all 5 folds (4,981 validation reviews per fold) × 3 seeds (0, 1, 2), as in projects 1–2,
and reported as mean ± std over the 15 runs. The seed changes the demonstrations (few-shot), the LoRA initialisation
and data order, or the MLP/LSTM initialisation; the folds stay the same for every system. 0-shot prompting has nothing
random in it, so its seeds 1 and 2 repeat seed 0 (they still run, for 15 runs like every setting). The MLP and LSTM are retrained on Snellius on these folds (`src/baselines.py`).

> The slides in `docs/presentation.pdf` follow this plan with **placeholder numbers**. Replace them as the runs finish.

## 0. Setup changes to the course code

The course scripts are written for AG News (4 topics). Changes needed:

| file | change |
|---|---|
| `notebooks/tutorial.ipynb` §3.0 | build `data/cross_validation_sets.pkl` from `mteb/imdb` with `part1.experiment.cross_validation_split` (seed 0, k=5), as in projects 1–2 |
| `utils/generate.py` | instruction for sentiment; parser for 2 classes; `--instruction_id`; `--k`, `--order` |
| `utils/generate.py` | replace generation + parsing by scoring: one forward pass, compare the next-token probabilities of `negative` and `positive`; no invalid answers, and gives p(positive) for calibration and abstention (slide 5) |
| `utils/fine_tuning.py` | sentiment instruction; `max_length` 256 → configurable (IMDB reviews average ≈ 300 Qwen tokens, so 256 cuts the ending, where the verdict usually is); `--train_size` |
| `utils/paraphrase.py` | sentence windows of 3 already handle long reviews; sample 100 reviews per class from fold 0 |
| `*.sh` | paths to our own Snellius folders; one job per setting |
| `src/` (new) | `evaluate.py` (accuracy per fold, invalid rate, label bias), `compare.py` (figures), `stress.py` (OOD sets, distractors) |

## 1. 0-shot and few-shot prompting (question 1)

**Model.** Qwen2.5-0.5B-Instruct only: supported by the course code, fits one A100 slot, fast enough for
5 × 5,000 reviews per setting. (A second model family is optional in the assignment; left out.)

**Framing: score the two words.** Prompt: "Is this movie review negative or positive? Answer with one word."
No text is generated: compare p("negative") and p("positive") for the next word and pick the larger.
Every review gets an answer. Also report the **label bias**: share of reviews predicted positive (true share is 50%).

**Hyperparameters**, one at a time from a base (0-shot):

| factor | values |
|---|---|
| instruction wording | plain · persona ("You are a film critic…") · with definitions of the labels |
| number of demonstrations k | 0 · 2 · 4 · 8 (balanced; demos truncated to 120 words to keep prompts short) |
| order of demonstrations (k=4) | negatives first · positives first · interleaved |

Sampling (temperature, top-p) is not an experiment: with scoring nothing is sampled, and temperature never changes which of the two probabilities is larger.

## 2. Fine-tuning with LoRA (question 2)

Why LoRA: freeze the 494M weights, learn W' = W + (α/r)·BA in the attention projections. With r=8 on
q, k, v, o that is 1.08M trainable parameters (0.22%); gradients and Adam state only for those, and the
adapter saved per fold is ≈ 4 MB instead of ≈ 1 GB.

| factor | values | what we record |
|---|---|---|
| rank r (attention q,k,v,o; lr 2e-4) | 4 · 8 · 16 | accuracy, trainable params |
| max length (tokens) | 256 · 512 | accuracy, share of truncated reviews, time |
| training reviews | 1k · 5k · all (20k) | accuracy, compared to the LSTM data-size curve of project 2 |

Resources per run from SLURM (`sacct`: elapsed, MaxRSS) and `torch.cuda.max_memory_allocated()`.

## 3. Comparisons (question 3)

- All systems on the same 5 folds: project 1 (logcounts small-MLP), project 2 (LSTM), Qwen 0-shot,
  Qwen 4-shot, Qwen LoRA.
- Uncertainty: paired, fold by fold, with the Bayesian correlated t-test (Benavoli et al., 2017, ROPE 0.5 points), as in project 2.
- Final numbers on the IMDB test set for LoRA and the LSTM.
- Resources: training time and prediction time per 1,000 reviews, hardware (CPU vs A100).

## 4. Robustness (question 4)

**Domain shift.** Same labels, different text:

| set | why | size |
|---|---|---|
| Yelp polarity | restaurants instead of films, similar length | 1,000 (balanced sample of test) |
| Rotten Tomatoes | films, but one-sentence critic snippets: length shift | 1,000 |

All five systems, no retraining; few-shot keeps its IMDB demonstrations.

**Paraphrases.** DIPPER (lexical 40, order 20) on 100 reviews per class from fold 0. Quality check:
read 50 pairs by hand (is the label kept?) and report it. Metric: share of reviews whose prediction is
unchanged. Systems: projects 1–2, Qwen 0-shot, Qwen LoRA.

**Stress test: an off-verdict distractor sentence.** Insert one sentence of the opposite polarity about
a side aspect ("The soundtrack is wonderful, though." into a negative review), either at the start or at
the end. Why: project 2's error analysis showed contrast words hurt both models, and an LSTM summarises
with its last state, so a sentence at the end should hurt it more; a bag-of-words model is order-blind.
Report the drop in accuracy per position and system. 20 hand-written distractors per polarity, sampled at random.

## 5. Avoiding errors (question 5)

Three ideas, none needing new labelled data:

| failure | idea |
|---|---|
| label bias | contextual calibration: divide out p(positive) of an empty review |
| paraphrase flips | predict on 3 paraphrases, flag disagreement |
| all of (4) | **abstain when unsure**: answer only when p(positive) is far from 0.5 |

Rationale for the pick (abstain): feasible, because scoring already gives p(positive) and the
threshold τ is one number set on the training folds; expected to work, because errors should sit near
p = 0.5 (check: share of wrong vs right answers with low confidence in the predictions we already have);
risk, confident errors under shift, so pair it with calibration. The extra mile (measuring accuracy
against the share answered) is **not** part of this plan.

## Compute budget (A100, rough)

| job | runs | time |
|---|---|---|
| prompting settings (≈ 7) × 5 folds | 35 | ≈ 4 GPU-h |
| LoRA settings (5) × 5 folds | 25 | ≈ 15 GPU-h |
| OOD + paraphrases + stress tests | ≈ 25 | ≈ 2 GPU-h |
| DIPPER (11B) paraphrasing, 200 reviews | 1 | ≈ 2 GPU-h |

## Slides (5, one per question of "Get to work!", same style as projects 1–2)

1. Prompting: model, how we decide (scoring), instruction, number and order of demonstrations; sampling does not apply
2. Fine-tuning: how LoRA works, rank, max tokens, data size, the trade-off chosen
3. Comparisons: all systems, cost, paired test
4. Robustness: domain shift (Yelp, Rotten Tomatoes), paraphrases, opposite-sentence stress test
5. Avoiding errors: three ideas, rationale for abstaining when unsure
