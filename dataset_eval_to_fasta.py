from datasets import load_dataset
from tqdm import tqdm
import gc
import os

# ================== CONFIG ==================
# Eval dataset (eukaryote subset) from the GENERator paper / sequence recovery benchmark.
# The original LLM evaluation uses the last 6144 bp as context and the next 30 bp as the label to predict.
# Here we use a shorter prefix (n=1644) for two reasons:
#   1. Significantly faster MMseqs2 alignment searches.
#   2. The most recent tokens carry the richest predictive signal; the suffix is what matters most for overlap detection.
# IMPORTANT: n and m below must match the values used in run_MMseqs2.sh (QEND = n + m).
dataset_name = "GenerTeam/sequence-recovery"
config = "eukaryote"
split = "test"
n = 2000  # context bases taken from the end of "sequence" (reduced from 6144 for speed)
m = 30    # label / ground-truth bases taken from the start of "label"

output_fasta = "eval.fasta"

max_sequences = None   # set to a small int for quick tests; None = all available
total_sequences = 30_000  # only used for tqdm progress bar estimate
# ===================================================

ds = load_dataset(dataset_name, config, split=split, streaming=True)

os.makedirs("fasta", exist_ok=True)
if os.path.exists(f"fasta/{output_fasta}"):
    os.remove(f"fasta/{output_fasta}")
with open(f"fasta/{output_fasta}", "w") as f:
    count = 0

    pbar = tqdm(total=total_sequences, desc="HF TO FASTA")

    for row in ds:
        seq = row["sequence"].strip()[-n:]
        seq = seq + row["label"].strip()[:m]

        if not seq:
            continue

        header = f">seq_{count}"

        f.write(header + "\n")
        f.write(seq + "\n")

        count += 1
        pbar.update(1)

        if max_sequences and count >= max_sequences:
            break

    pbar.close()

print(f"DONE. {count:,} seqs were written to {output_fasta}")


pbar.close()
del ds
gc.collect()