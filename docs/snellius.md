# Running the experiments on Snellius

Every experiment on the 5 folds (the same folds as projects 1–2) runs with **seeds 0, 1, 2**, so every result is
mean ± std over 5 folds × 3 seeds, as in projects 1–2. 0-shot prompting has nothing random in it (no demonstrations,
no sampling, no training), so its seeds 1 and 2 repeat seed 0; they run anyway, so every setting has 15 runs.

| | script | settings | jobs |
|---|---|---|---|
| Q1 prompting | `jobs/submit_prompting.sh` | 3 instructions (k = 0) · k = 2, 4, 8 · order neg/pos first, × 3 seeds | 24 |
| Q1 other LLMs | `jobs/submit_llms.sh` | Qwen2.5-1.5B · Llama-3.2-1B · SmolLM2-1.7B, plain 0-shot (seed 0 only) | 3 |
| Q2 LoRA | `jobs/submit_lora.sh` | base · r 4, 16 · 256 tokens · 1k, 5k reviews · 2, 3 epochs · lr 1e-4, 5e-4, × 3 seeds | 30 |
| Q3 baselines | `jobs/submit_baselines.sh` | MLP (project 1) · LSTM (project 2), × 3 seeds | 6 |
| Q4 robustness | `jobs/single/robust_baselines.sh` | fold-0 MLP and LSTM on `data/robust/*` | 1 |
| Q4 paraphrases | `jobs/single/dipper.sh`, `jobs/single/robust_llm.sh` | DIPPER (11B) rewrites the 200 reviews of `data/robust/imdb.json`; all systems score them | 3 |

Each submit script **skips a setting whose `summary.json` already exists**, so copying earlier results to Snellius
first means only the missing runs are submitted (10 LoRA jobs and the 6 baseline jobs at the moment).

GloVe for the LSTM: `src/make_glove.py`, once on the login node (step 3).

Code: `src/score.py` (one prompting setting), `src/finetune.py` (one LoRA setting), `src/baselines.py` (MLP or LSTM, one
seed), `src/robust_baselines.py`, and `src/summarize_{prompting,lora,baselines,robust}.py` (tables).

## 1. Copy the project to Snellius (on your laptop)

```bash
cd ~/Projects/uva-msai/nlp1
P=sentiment-classification-llm-prompting-lora

# code, jobs, folds (32 MB), robustness test sets, BPE tokenizer of project 1
rsync -avz --progress --exclude docs --exclude slides --exclude notebooks --exclude logs --exclude results \
  $P/ snellius-nlp1:~/$P/

# the finished runs, without the LoRA adapters (so the submit scripts skip them)
rsync -avz --progress --exclude adapters $P/results/ snellius-nlp1:~/$P/results/
```

## 2. Python environment (once, on the login node)

```bash
ssh snellius-nlp1
module purge
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
python -m venv ~/venvs/nlp1
source ~/venvs/nlp1/bin/activate
pip install --upgrade pip
pip install torch transformers datasets numpy accelerate peft tokenizers nltk
```

If `~/venvs/nlp1` exists already, only add what is new: `source ~/venvs/nlp1/bin/activate && pip install tokenizers nltk`.

## 3. Downloads (once, on the login node: compute nodes have no internet)

```bash
cd ~/sentiment-classification-llm-prompting-lora
source ~/venvs/nlp1/bin/activate
python -c "from transformers import AutoTokenizer, AutoModelForCausalLM as M; m='Qwen/Qwen2.5-0.5B-Instruct'; AutoTokenizer.from_pretrained(m); M.from_pretrained(m)"
# the other LLMs of slide 1 (jobs/submit_llms.sh). Llama is gated: accept its licence on huggingface.co, then
# `huggingface-cli login` with a read token, once
for m in Qwen/Qwen2.5-1.5B-Instruct meta-llama/Llama-3.2-1B-Instruct HuggingFaceTB/SmolLM2-1.7B-Instruct; do
  python -c "from transformers import AutoTokenizer, AutoModelForCausalLM as M; m='$m'; AutoTokenizer.from_pretrained(m); M.from_pretrained(m)"
done
python -c "import nltk; nltk.download('punkt_tab')"
python src/make_glove.py     # GloVe 42B (1.9 GB) -> data/glove/*.npz, the IMDB words only; about 15 minutes
ls data/cross_validation_sets.pkl data/BPE_tokenizer_vs_5000_mf_2.json data/glove/ data/robust/
rm data/glove/glove.42B.300d.zip     # optional, once the two .npz files are there
pip install sentencepiece protobuf   # DIPPER's T5 tokenizer
python -c "from huggingface_hub import snapshot_download as d; d('google/t5-v1_1-xxl', allow_patterns=['spiece.model', '*.json']); d('kalpeshk2011/dipper-paraphraser-xxl', allow_patterns=['*.safetensors', '*.json'])"   # DIPPER, 45 GB
```

## 4. Test jobs first (a few minutes each)

```bash
mkdir -p logs
sbatch --time=00:15:00 --job-name=test jobs/single/prompting.sh --k 4 --folds 0 --limit 500 --out results/test
sbatch --time=00:15:00 --job-name=test_lora jobs/single/lora.sh --folds 0 --train_size 1000 --limit 500 --out results/test
sbatch --time=00:15:00 --job-name=test_mlp jobs/single/baselines.sh --system mlp --folds 0 --out results/test
sbatch --time=00:15:00 --job-name=test_lstm jobs/single/baselines.sh --system lstm --folds 0 --train_limit 3000 --limit 500 --epochs 2 --out results/test
squeue -u $USER          # wait until they are gone
tail logs/test*_*.out
```

What to look for:
- prompting: `fold 0: accuracy 0.9…, label mass 0.99…`
- LoRA: loss going down, accuracy above 0.9
- MLP: a full fold, about 0.88 after 10 epochs (88.4% on the laptop)
- LSTM: the run finishes with an accuracy above 0.6 (2 epochs on 3,000 reviews only checks that it runs)

## 5. All experiments

```bash
bash jobs/submit_prompting.sh       # 0 jobs if the earlier results were copied
bash jobs/submit_llms.sh            # other LLMs, same 0-shot prompt: 3 jobs
bash jobs/submit_lora.sh            # full A100s; or: bash jobs/submit_lora.sh gpu_mig (only epochs and lr are new: 12 jobs)
bash jobs/submit_baselines.sh       # half A100s by default
squeue -u $USER                     # PD = waiting, R = running
tail -f logs/b_lstm_s0_*.out        # follow one job
scancel <jobid>                     # stop one job if needed
```

When the baselines are done, run them on the robustness test sets:

```bash
sbatch jobs/single/robust_baselines.sh
```

Paraphrases: DIPPER rewrites the 200 IMDB reviews (3 minutes on an A100), then the fold-0 MLP and LSTM and the four
Qwen systems score them. Qwen scores the originals again in the same job (to `results/robust_gpu`), so that "prediction
changes" compares two runs in the same setup (Qwen's other robustness results were made on a laptop).

```bash
J=$(sbatch --parsable jobs/single/dipper.sh)
sbatch --dependency=afterok:$J --partition=gpu_a100 --cpus-per-task=18 jobs/single/robust_baselines.sh --sets paraphrase
sbatch --dependency=afterok:$J --partition=gpu_a100 --cpus-per-task=18 jobs/single/robust_llm.sh --sets imdb paraphrase --out results/robust_gpu
```

If a job runs out of time (`TIMEOUT` in `sacct -u $USER`), give it more:
`sbatch --time=03:00:00 jobs/single/<script>.sh <same arguments>`. If prompting runs out of memory, add `--max_tokens 16384`.

## 6. Results

```bash
python src/summarize_prompting.py
python src/summarize_lora.py
python src/summarize_baselines.py
python src/summarize_robust.py
```

Each prints one row per setting: accuracy mean ± std over folds and seeds, share predicted positive (label bias; the
true share is about 50%) and the cost (time, GPU memory). Copy everything back to the laptop, without the adapters:

```bash
rsync -avz --exclude adapters --exclude models snellius-nlp1:~/sentiment-classification-llm-prompting-lora/results/ \
  ~/Projects/uva-msai/nlp1/sentiment-classification-llm-prompting-lora/results/
```

## Notes on the baselines

- `src/baselines.py` rebuilds project 1's small MLP on log counts and project 2's LSTM (`linear · 64 · frozen`, 89.2%)
  inside this project, so they run on Snellius without the project 1–2 folders.
- They use the same folds as Qwen (the seed-0 split). The seed sets the initialisation, batch order and dropout.
  In projects 1–2 the seed also reshuffled the folds (seeds 0, 3, 5). Keeping the folds fixed means every system is
  scored on the same 5 × 4,981 reviews, so the comparison on slide 3 can be paired fold by fold.
- Like projects 1–2, each run keeps the epoch with the lowest loss on the validation fold.
