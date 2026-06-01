"""
Sequence recovery: training-free generative DNA eval.

Given a fixed-length DNA context, generate the next N tokens and score the
exact-base recovery accuracy against the held-out continuation.

Supports splitting the evaluation set into:
  - contaminated
  - clean
  - both
  - all

Contamination IDs are row positions from the original dataset order.

Three model families are supported via a single flag:
  --backend hf       (default) Carbon, GENERator, or any HF causal LM
  --backend evo2     official `evo2` inference library

Tag flags (mutually exclusive):
  --add_dna_tag      prepend <dna> to each sequence (Carbon hybrid models)
  --add_bos          prepend <s> (GENERator pure-DNA)
  (default)          no prefix — Evo2

Eukaryote / bacteria / others come from the GenerTeam/sequence-recovery dataset.

Example:
  # Carbon 3B hybrid (flagship)
  python sequence_recovery.py \
      --model HuggingFaceBio/Carbon-3B \
      --data_type eukaryote --add_dna_tag --bf16

  # GENERator
  python sequence_recovery.py \
      --model GenerTeam/GENERator-v2-eukaryote-3b-base \
      --data_type eukaryote --add_bos --bf16

  # Evo2 7B (1 GPU)
  python sequence_recovery.py \
      --model evo2_7b --backend evo2 \
      --data_type eukaryote --gen_len_bp 30

  # Clean / contaminated split
  python sequence_recovery.py \
      --model YOUR_MODEL \
      --data_type eukaryote \
      --contam_ids_path contaminated_ids.json \
      --eval_subset contaminated

  python sequence_recovery.py \
      --model YOUR_MODEL \
      --data_type eukaryote \
      --contam_ids_path contaminated_ids.json \
      --eval_subset clean
"""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sequence recovery eval")
    p.add_argument("--model", required=True, help="HF repo / local path / evo2 model name")
    p.add_argument("--revision", default=None)
    p.add_argument("--backend", choices=["hf", "evo2"], default="hf")
    p.add_argument("--data_path", default="hf://datasets/GenerTeam/sequence-recovery")
    p.add_argument("--data_type", choices=["eukaryote", "bacteria", "others"], default="eukaryote")
    p.add_argument("--output_dir", default="./results/sequence_recovery")
    p.add_argument("--max_seq_len", type=int, default=6144, help="Context length in bp")
    p.add_argument("--gen_len", type=int, default=5, help="HF: number of tokens to generate")
    p.add_argument("--gen_len_bp", type=int, default=30, help="Evo2: number of bases to generate")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--add_dna_tag", action="store_true", help="Prepend <dna> (Carbon hybrid)")
    p.add_argument("--add_bos", action="store_true", help="Prepend <s> (GENERator pure-DNA)")
    p.add_argument("--max_samples", type=int, default=None, help="For quick testing")
    p.add_argument("--shard_idx", type=int, default=0, help="0-based row shard index")
    p.add_argument("--n_shards", type=int, default=1, help="Total number of row shards")

    p.add_argument(
        "--contam_ids_path",
        default=None,
        help="Path to contamination row positions. Supports JSON list, JSONL, or plain text (one int per line).",
    )
    p.add_argument(
        "--eval_subset",
        choices=["all", "contaminated", "clean", "both"],
        default="all",
        help="Evaluate only contaminated, only clean, all rows, or both splits.",
    )
    return p.parse_args()


class SuppressSpecialTokens:
    def __init__(self, ids):
        self.ids = ids

    def __call__(self, input_ids, scores):
        for tid in self.ids:
            scores[:, tid] = -float("inf")
        return scores


def _prefix(args) -> str:
    if args.add_dna_tag:
        return "<dna>"
    if args.add_bos:
        return "<s>"
    return ""


def _truncate(seq: str, max_seq_len: int) -> str:
    """Keep rightmost bases; round down to a multiple of 6 for 6-mer tokenizers."""
    n = (min(len(seq), max_seq_len) // 6) * 6
    return seq[-n:]


def calculate_accuracy(preds, labels, seq_len=30):
    out = []
    for label, pred in zip(labels, preds):
        match = sum(1 for i in range(min(len(label), len(pred), seq_len)) if label[i] == pred[i])
        out.append(match / seq_len)
    return out


def load_contam_ids(path: str | None) -> set[int]:
    """
    Load contamination row positions from:
      - JSON list: [1, 4, 10]
      - JSONL: one integer per line, or objects containing an id field
      - plain text: one integer per line
    """
    if path is None:
        return set()

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"contam_ids_path not found: {path}")

    text = p.read_text().strip()
    if not text:
        return set()

    # Try JSON first.
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return {int(x) for x in obj}
        if isinstance(obj, dict):
            # Common fallback keys.
            for key in ["contaminated", "ids", "rows", "positions", "row_ids"]:
                if key in obj and isinstance(obj[key], list):
                    return {int(x) for x in obj[key]}
            # If dict values are lists, flatten them.
            vals = []
            for v in obj.values():
                if isinstance(v, list):
                    vals.extend(v)
            if vals:
                return {int(x) for x in vals}
            raise ValueError(
                "JSON contam file is a dict, but no supported list-like key was found."
            )
    except json.JSONDecodeError:
        pass

    ids = set()
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            ids.add(int(s))
            continue
        except ValueError:
            pass

        # JSONL object lines with common keys
        try:
            row = json.loads(s)
            if isinstance(row, int):
                ids.add(int(row))
            elif isinstance(row, dict):
                for key in ["id", "idx", "row_id", "position", "pos", "index"]:
                    if key in row:
                        ids.add(int(row[key]))
                        break
                else:
                    raise ValueError(f"Could not find an integer id field in JSONL line: {s}")
            else:
                raise ValueError(f"Unsupported JSONL entry: {s}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Could not parse contam id line: {s}") from e

    return ids


def add_row_id(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure a stable original row position column exists.
    This should happen before sampling or sharding.
    """
    df = df.copy()
    if "row_id" not in df.columns:
        df.insert(0, "row_id", np.arange(len(df), dtype=np.int64))
    return df


def filter_subset(df: pd.DataFrame, contam_ids: set[int], eval_subset: str) -> pd.DataFrame:
    if eval_subset == "all":
        return df
    if not contam_ids:
        raise ValueError("--contam_ids_path is required for contaminated/clean/both evaluation")

    is_contam = df["row_id"].isin(contam_ids)
    if eval_subset == "contaminated":
        return df[is_contam].reset_index(drop=True)
    if eval_subset == "clean":
        return df[~is_contam].reset_index(drop=True)

    raise ValueError(f"Unsupported eval_subset: {eval_subset}")


def make_hashes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Stable hash based on original row_id + sequence content.
    """
    df = df.copy()
    df["hash"] = df.apply(
        lambda row: hashlib.md5(f"{int(row['row_id'])}_{row['sequence']}".encode()).hexdigest()[:16],
        axis=1,
    )
    return df


def hf_shard(shard_id, records, args, dtype_str):
    """Generate continuations on one GPU for a list of sequences."""
    torch.cuda.set_device(shard_id)
    device = f"cuda:{shard_id}"
    dtype = torch.bfloat16 if dtype_str == "bfloat16" else torch.float32

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision,
        trust_remote_code=True,
        torch_dtype=dtype,
    ).to(device).eval()

    special_ids = getattr(tok, "all_special_ids", []) or []
    logits_processor = LogitsProcessorList([SuppressSpecialTokens(special_ids)])

    prefix = _prefix(args)
    preds = []

    with tqdm(total=len(records), desc=f"gpu{shard_id}", unit="seq") as pbar:
        for i in range(0, len(records), args.batch_size):
            batch = records[i : i + args.batch_size]
            seqs = [prefix + _truncate(r["sequence"], args.max_seq_len) for r in batch]
            enc = tok(seqs, add_special_tokens=False, return_tensors="pt", padding=True, truncation=False)
            enc = {k: v.to(device) if hasattr(v, "to") else v for k, v in enc.items()}

            with torch.inference_mode():
                out = model.generate(
                    **enc,
                    max_new_tokens=args.gen_len,
                    pad_token_id=tok.pad_token_id,
                    do_sample=False,
                    logits_processor=logits_processor,
                )

            new_ids = out[:, -args.gen_len:]

            # tag-mode needs per-row decode to keep DNA bases
            if args.add_dna_tag:
                decoded = [tok.decode(new_ids[j].tolist()) for j in range(new_ids.shape[0])]
            else:
                decoded = tok.batch_decode(new_ids, skip_special_tokens=True)

            for r, txt in zip(batch, decoded):
                preds.append({"hash": r["hash"], "pred": txt})
            pbar.update(len(batch))

    return preds


def run_hf(df: pd.DataFrame, args, dtype_str: str):
    records = df[["sequence", "hash"]].to_dict("records")
    n_gpus = torch.cuda.device_count()
    if n_gpus == 0:
        raise RuntimeError("No GPU available")

    shard_size = (len(records) + n_gpus - 1) // n_gpus
    all_preds = []

    with ProcessPoolExecutor(max_workers=n_gpus) as ex:
        futs = {
            ex.submit(hf_shard, g, records[g * shard_size : (g + 1) * shard_size], args, dtype_str): g
            for g in range(n_gpus)
            if g * shard_size < len(records)
        }
        for f in as_completed(futs):
            all_preds.extend(f.result())

    return all_preds


def run_evo2(df: pd.DataFrame, args):
    from evo2_runtime import preload_cudnn_libraries

    preload_cudnn_libraries()
    from evo2 import Evo2

    model_name = args.model.split("/")[-1]
    model = Evo2(model_name)

    preds = []
    seqs = df["sequence"].tolist()
    hashes = df["hash"].tolist()

    with tqdm(total=len(seqs), desc="evo2", unit="seq") as pbar:
        for i in range(0, len(seqs), args.batch_size):
            batch = seqs[i : i + args.batch_size]
            batch_hashes = hashes[i : i + args.batch_size]
            prompts = [s[-min(len(s), args.max_seq_len):] for s in batch]

            try:
                out = model.generate(prompt_seqs=prompts, n_tokens=args.gen_len_bp, temperature=0.0, top_k=1)
                for h, gen in zip(batch_hashes, out.sequences):
                    preds.append({"hash": h, "pred": gen})
            except (RuntimeError, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
                for s, h in zip(batch, batch_hashes):
                    out = model.generate(
                        prompt_seqs=[s[-args.max_seq_len:]],
                        n_tokens=args.gen_len_bp,
                        temperature=0.0,
                        top_k=1,
                    )
                    preds.append({"hash": h, "pred": out.sequences[0]})

            pbar.update(len(batch))

    return preds


def evaluate_split(df: pd.DataFrame, args, dtype_str: str, split_name: str):
    print("=" * 70)
    print(f"Split: {split_name} | model={args.model} | backend={args.backend} | data={args.data_type}")
    print("=" * 70)

    split_df = df.copy()

    if args.max_samples:
        split_df = split_df.sample(min(args.max_samples, len(split_df)), random_state=0).reset_index(drop=True)

    if len(split_df) == 0:
        raise ValueError(f"Split '{split_name}' is empty after filtering/sampling.")

    split_df = make_hashes(split_df)

    print(f"Loaded {len(split_df)} sequences ({split_df['type'].value_counts().to_dict() if 'type' in split_df else 'n/a'})")

    t0 = time.time()
    if args.backend == "evo2":
        preds = run_evo2(split_df, args)
    else:
        preds = run_hf(split_df, args, dtype_str)
    print(f"Generation took {time.time() - t0:.1f}s")

    pred_df = pd.DataFrame(preds)
    out = split_df.merge(pred_df, on="hash", how="left")
    out["pred"] = out["pred"].fillna("")
    out["accuracy"] = calculate_accuracy(out["pred"].tolist(), out["label"].tolist())

    overall = float(out["accuracy"].mean())
    by_type = out.groupby("type")["accuracy"].mean() if "type" in out.columns else None

    print(f"\nOverall accuracy ({split_name}): {overall:.4f}")
    if by_type is not None:
        print("Per-type:")
        for t, v in by_type.items():
            print(f"  {t}: {v:.4f}")

    os.makedirs(args.output_dir, exist_ok=True)
    model_tag = args.model.split("/")[-1]
    dtype_tag = dtype_str
    split_tag = split_name
    shard_tag = f"_shard{args.shard_idx}of{args.n_shards}" if args.n_shards > 1 else ""
    base = f"{model_tag}_{args.data_type}_{split_tag}_{dtype_tag}{shard_tag}"

    parquet = os.path.join(args.output_dir, f"{base}.parquet")
    summary = os.path.join(args.output_dir, f"{base}.json")
    cols = [c for c in ["row_id", "hash", "type", "label", "pred", "accuracy"] if c in out.columns]
    out[cols].to_parquet(parquet)

    with open(summary, "w") as f:
        json.dump(
            {
                "model": args.model,
                "revision": args.revision,
                "backend": args.backend,
                "data_type": args.data_type,
                "split": split_name,
                "num_sequences": int(len(out)),
                "overall_accuracy": overall,
                "type_accuracy": {k: float(v) for k, v in (by_type.items() if by_type is not None else [])},
                "dtype": dtype_str,
                "shard_idx": int(args.shard_idx),
                "n_shards": int(args.n_shards),
                "contam_ids_path": args.contam_ids_path,
            },
            f,
            indent=2,
        )

    print(f"\nSaved {parquet}\n      {summary}")
    return out


def main():
    args = parse_args()

    assert not (args.add_dna_tag and args.add_bos), "--add_dna_tag and --add_bos are mutually exclusive"
    if args.n_shards < 1:
        raise ValueError("--n_shards must be >= 1")
    if not 0 <= args.shard_idx < args.n_shards:
        raise ValueError("--shard_idx must satisfy 0 <= shard_idx < n_shards")

    dtype_str = "bfloat16" if args.bf16 else "float32"

    print("=" * 70)
    print(f"Sequence recovery · model={args.model} · backend={args.backend} · data={args.data_type}")
    print(f"eval_subset={args.eval_subset}")
    print("=" * 70)

    df = pd.read_parquet(f"{args.data_path}/{args.data_type}/test.parquet")
    df = add_row_id(df)

    contam_ids = load_contam_ids(args.contam_ids_path)

    if args.n_shards > 1:
        total_before_shard = len(df)
        df = df.iloc[args.shard_idx :: args.n_shards].reset_index(drop=True)
        if len(df) == 0:
            raise ValueError(
                f"Shard {args.shard_idx}/{args.n_shards} has no rows from {total_before_shard} sequences"
            )
        print(f"Shard {args.shard_idx}/{args.n_shards}: selected {len(df)} of {total_before_shard} sequences")

    print(f"Loaded {len(df)} sequences total before contamination split")

    if args.eval_subset == "both":
        contaminated_df = filter_subset(df, contam_ids, "contaminated")
        clean_df = filter_subset(df, contam_ids, "clean")
        print(f"Contaminated split size: {len(contaminated_df)}")
        print(f"Clean split size: {len(clean_df)}")
        evaluate_split(contaminated_df, args, dtype_str, "contaminated")
        evaluate_split(clean_df, args, dtype_str, "clean")
        return

    split_df = filter_subset(df, contam_ids, args.eval_subset)
    print(f"Split '{args.eval_subset}' size: {len(split_df)}")
    evaluate_split(split_df, args, dtype_str, args.eval_subset)


if __name__ == "__main__":
    main()