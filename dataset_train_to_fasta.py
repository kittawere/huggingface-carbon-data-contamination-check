from datasets import load_dataset
from tqdm import tqdm
import gc
import os

# ================== CONFIG ==================
# Training corpus (eukaryote_generator subset) used for Carbon models.
# Note: "hf-carbon/carbon-pretraining-corpus" and "HuggingFaceBio/carbon-pretraining-corpus"
# resolve to the same repository on the Hub.
dataset_name = "hf-carbon/carbon-pretraining-corpus"
config = "eukaryote_generator"
split = "train"

output_fasta = "train.fasta" #"train.fasta"

max_sequences = None      # set to a small int for quick tests; None = full run (very large)
total_sequences = 46_000_000  # only used for tqdm progress bar estimate (approximate)
# ===================================================

ds = load_dataset(dataset_name, config, split=split, streaming=True)

os.makedirs("fasta", exist_ok=True)
if os.path.exists(f"fasta/{output_fasta}"):
    os.remove(f"fasta/{output_fasta}")
with open(f"fasta/{output_fasta}", "w") as f:
    count = 0

    pbar = tqdm(total=total_sequences, desc="HF TO FASTA")

    for row in ds:
        seq = row["sequence"].strip()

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

import time # prevent werid errors closing the ds
time.sleep(2)

pbar.close()
del ds
gc.collect()