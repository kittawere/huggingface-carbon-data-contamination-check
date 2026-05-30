#!/usr/bin/env bash
#
# run_MMseqs2.sh
# --------------
# Aligns the eval sequences against the training corpus using MMseqs2 and
# computes what fraction of the eval set has a near-exact match in the training data,
# with special attention to the suffix region that the LLM was asked to predict.
#
# Prerequisites:
#   - MMseqs2 installed and in PATH
#   - fasta/train.fasta and fasta/eval.fasta already generated
#   - Significant disk space and RAM (the training DB is huge)
#
# Output:
#   - results, results_end, summary.txt
#

set -euo pipefail

# === CONFIGURATION (must match dataset_eval_to_fasta.py) ===
EVAL_N=2000   # context length used when building eval.fasta
EVAL_M=30     # label length used when building eval.fasta
QEND=$((EVAL_N + EVAL_M))   # alignments must reach this position in the query
# ========================================================

mkdir -p db

# Build the training database 
mmseqs createdb fasta/train.fasta db/train_db #--compressed 1 # do not use compressed (it broke aligment)

# Run the nucleotide search (search-type 3)
mmseqs easy-search fasta/eval.fasta db/train_db results tmp \
    --search-type 3 \
    --split-memory-limit 20G \
    --cov-mode 0 \
    -s 7.5 \
    --max-seqs 30000 \
    --cov 0.95 \
    --min-seq-id 0.95 \
    --min-aln-len 1630 \
    --alignment-mode 3 \
    --format-output "query,target,pident,qlen,tlen,qstart,qend,tstart,tend,evalue,bits,qcov"

# The commented block below is the original invocation with inline explanations
# (kept for reference / future tuning):
#
#mmseqs easy-search fasta/eval.fasta db/train_db results tmp \
#    --search-type 3 \          # nucleotides
#    --split-memory-limit 20G \ #my poor machine
#    --cov-mode 0 \             # full search
#    -s 7.5 \                   # max precision
#    --max-seqs 30000 \         # almost no filter, i dont wanna lose any seq
#    --cov 0.95 \               # at least 95%
#    --min-seq-id 0.95 \        # at least 95%
#    --min-aln-len 1630 \       # so in the eval.py gives at least 60% acc
#    --alignment-mode 3 \       # use seq id
#    --format-output "query,target,pident,qlen,tlen,qstart,qend,tstart,tend,evalue,bits,qcov"

# Filter to keep only alignments that reach the end of the *prediction target* region.
# Only consider an eval sequence as "present in training" if the training sequence
# overlaps the suffix that the model was supposed to predict (i.e., qend == QEND). (last 30 pb)
# This filter only produces correct results when EVAL_N and EVAL_M above exactly
# match the values used to generate eval.fasta.
awk -F'\t' -v qend="$QEND" '$7 == qend' results > results_end

# Compute overlap statistics
total=$(grep -c "^>" fasta/eval.fasta)
present=$(cut -f1 results_end | sort -u | wc -l)

awk -v p="$present" -v t="$total" 'BEGIN {
    printf "Total eval entries: %d\n", t
    printf "Entries found in results: %d\n", p
    printf "Percentage of eval entries overlapping with train: %.2f%%\n", (p / t) * 100
}' | tee summary.txt

echo "Done. See summary.txt for the final overlap percentage."