#!/usr/bin/env python3

import json
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("alignment_file")
    parser.add_argument(
        "-o",
        "--output",
        default="contaminated_ids.json",
    )
    args = parser.parse_args()

    contaminated = set()

    with open(args.alignment_file) as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            first_col = line.split()[0]

            if not first_col.startswith("seq_"):
                continue

            idx = int(first_col.removeprefix("seq_"))
            contaminated.add(idx)

    contaminated = sorted(contaminated)

    with open(args.output, "w") as f:
        json.dump(contaminated, f)

    print(f"Found {len(contaminated)} unique contaminated sequences")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()