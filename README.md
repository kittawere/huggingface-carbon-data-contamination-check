# Carbon Dataset Overlap Check

Investigation of potential training/evaluation data leakage for the Carbon family of genomic language models [HuggingFace's Carbon-3B and related models](https://github.com/huggingface/carbon) on the sequence-recovery eval (only eukaryote)

## Goal

The Carbon models report strong results on the sequence-recovery benchmark published with the GENERator paper. This repository checks whether a substantial fraction of the *eukaryote* evaluation sequences (specifically their critical suffix regions) also appear in the *eukaryote_generator* portion of the Carbon pre-training corpus. High overlap would suggest the evaluation may not be entirely independent of training data.

I used sensitive nucleotide alignment via MMseqs2 (≥95 % identity, full coverage, minimum 1630 bp alignment) and retain only hits that reach the exact region the model was asked to predict (The next 30 pb).

## Pipeline Overview

1. **Generate FASTA files**
   - `dataset_train_to_fasta.py` — streams the huge training subset and writes `fasta/train.fasta`.
   - `dataset_eval_to_fasta.py` — streams the evaluation set, concatenates the context (last `n` bases) + label (first `m` bases), and writes `fasta/eval.fasta`.

2. **(Optional) Clean previous run**
   - `rm_MMseqs2_run.sh` — removes `tmp/`, `db/`, `results*`, and `summary.txt`.

3. **Run MMseqs2 search + overlap analysis**
   - `run_MMseqs2.sh` — builds the MMseqs2 database from the training FASTA, performs the search, filters alignments to those covering the prediction suffix, and computes the percentage of eval sequences that have a near-exact match in the training data.

4. **Inspect results**
   - `summary.txt` contains the final counts and overlap percentage.

## Why the dataset scripts use "ugly" Python loops

The conversion scripts (`dataset_train_to_fasta.py` and `dataset_eval_to_fasta.py`) use a straightforward `for` loop over the Hugging Face `datasets` streaming iterator, writing one FASTA record at a time.

This was an explicit trade-off between resource usage, development effort, and execution speed:

- Using a simple streaming loop avoids materializing the entire (very large) training dataset or its unnecessary columns in memory or on disk at any point.
- It was significantly faster to implement and debug than building a full `dataset.map()` + export pipeline.

The cost is slower wall-clock time due to pure Python row-by-row I/O and progress updates.

## Important Configuration

Both Python scripts expose `n` (context length) and `m` (label length) at the top.

- The original sequence-recovery evaluation for the LLM uses `n=6144`, `m=30`.
- This repository defaults to `n=2000`, `m=30` because:
  - It makes the MMseqs2 search dramatically faster.
  - The most recent tokens are the most informative; the suffix overlap is what matters for the leakage question.
- **Critical**: `run_MMseqs2.sh` contains matching `EVAL_N` / `EVAL_M` constants. Changing them requires updating the shell script so the `QEND` filter remains correct (`QEND = n + m`).

## Design choices for sequence length and alignment filters

The values used for context length and MMseqs2 filtering parameters are not arbitrary.

- **Context length (n = 2000 instead of 6144)**: The official Carbon sequence-recovery evaluation uses the last 6144 bp as context before asking the model to predict the next 30 bp. I used a shorter prefix (2000 bp) for two reasons: it makes the MMseqs2 search dramatically faster on the huge training corpus, and the most recent tokens carry the strongest predictive signal anyway. The suffix region is what the model was actually evaluated on, so it is the relevant part for detecting potential leakage.

- **Minimum alignment length (1630 bp)**: I empirically tested the official `sequence_recovery.py` evaluation script on Carbon-3B with `--max_seq_len 6144` versus `--max_seq_len 1600`. Accuracy only dropped from ~61 % to ~60 %. This indicates that 1600 bp is effectively the minimum context length at which the model still performs almost as well on the benchmark. Requiring alignments of at least 1630 bp (that also fully cover the critical 30 bp prediction region) is therefore a conservative and meaningful threshold for sequences that would have given the model a substantial unfair advantage.

## Requirements

- Python 3 with `datasets` and `tqdm` (e.g. `pip install datasets tqdm`).
- [MMseqs2](https://mmseqs.com/) installed and available in `$PATH`.
- Substantial disk space (training FASTA + database can exceed 1000 GB) and RAM.
- Time: the full training subset download + conversion is extremely large; consider using `max_sequences` for testing.

## Usage Example (quick test)

```bash
# 1. Clean (optional)
bash rm_MMseqs2_run.sh

# 2. Small test runs
python dataset_train_to_fasta.py   # edit max_sequences first
python dataset_eval_to_fasta.py    # edit max_sequences first

# 3. Run alignment (first time you may need to build the DB explicitly)
bash run_MMseqs2.sh
```

Then inspect `summary.txt`.

For a full run, leave `max_sequences=None` and be prepared for long execution times.

## Output Interpretation

The final percentage in `summary.txt` indicates what fraction of the (shortened) eukaryotic evaluation sequences have a highly similar counterpart in the training corpus *that also covers the 30 bp region the model had to predict*.

High overlap does not automatically prove overfitting, but it is a signal worth discussing with the model authors.

## License / Credits

This is just a weekend project, I dont care much about the code... lets say MIT **like anyone will care LOL** 

Also I used llms to fix my ugly pythom comments, to help me navigate the complex MMseqs options and to write this Readme.md, so thats why all the repo reads so "robotic", if you whant to contact me, my X is on my github or make a github isuue.

All datasets belong to their respective owners (Hugging Face, GenerTeam, etc.). MMseqs2 is used under its own license.

FINAL Note: The reported overlap is given as >56% (measured: 56.75%). During MMseqs database generation I ran out of disk space and had to remove the original FASTA file. I believe this did not affect the final result, but since I have not fully verified that assumption, I report the more conservative value.



# UPDATE / 2º commit

Well, it looks like the carbon models are very, very good. After a review with the carbon [team](https://github.com/huggingface/carbon/issues/25), it seems the model is quite robust. I added 2 more files:

- ``resolved/eval.py``: a GPT-5.5 hack of [sequence_recovery.py](https://github.com/huggingface/carbon/blob/main/evaluation/sequence_recovery.py)

- ``resolved/make_contaminated_ids.py``: a GPT-5.5 adapter from ``results_end`` to a list that ``resolved/eval.py`` can understand

> GPT-5.5 hack → yeah, LLMs, I just glanced over the code. It doesn’t seem to be wrong, but I haven’t manually tested all of its logic, so all of this could be a hallucination. But since the dataset was "the intended" one, this is just a quick test out of curiosity.

So basically, the "contaminated" sequences give a ~59% recovery rate, while the "uncontaminated" ones give ~61%... so it’s a very robust model.

I could go on a rant about why this is the case, but since I won’t test them, I don’t see the point.

NOW that I see the dataset is very nice, I will try to do something cool... maybe, maybe not :V