"""Compare two runs of bench_ops, op by op and shape by shape.

For each op and shape, the table shows both medians, the difference in percent
and both p10 to p90 ranges. A row is marked when the medians differ by more than
the p10 to p90 spread of either run.
"""

import argparse
import csv
import sys
from pathlib import Path

Key = tuple[str, str, str]
Timing = tuple[float, float, float]


def read_run(path: Path) -> dict[Key, Timing]:
    with path.open(newline="") as f:
        return {
            (row["op"], row["phase"], row["shape"]): (
                float(row["median_us"]),
                float(row["p10_us"]),
                float(row["p90_us"]),
            )
            for row in csv.DictReader(f)
        }


def compare(
    baseline: dict[Key, Timing], candidate: dict[Key, Timing]
) -> list[tuple[str, ...]]:
    rows = []
    for key, (base_median, base_p10, base_p90) in baseline.items():
        if key not in candidate:
            continue
        median, p10, p90 = candidate[key]
        difference = (median - base_median) / base_median * 100
        spread = max(base_p90 - base_p10, p90 - p10)
        rows.append(
            (
                *key,
                f"{base_median:.2f}",
                f"{median:.2f}",
                f"{difference:+.1f}%",
                f"{base_p10:.2f}-{base_p90:.2f}",
                f"{p10:.2f}-{p90:.2f}",
                "*" if abs(median - base_median) > spread else "",
            )
        )
    return rows


def print_table(rows: list[tuple[str, ...]]) -> None:
    header = (
        "op",
        "phase",
        "shape",
        "baseline us",
        "candidate us",
        "difference",
        "baseline p10-p90",
        "candidate p10-p90",
        "",
    )
    widths = [max(len(row[i]) for row in [header, *rows]) for i in range(len(header))]
    for row in [header, *rows]:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())
    print("\n* the medians differ by more than the p10 to p90 spread of either run")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="CSV output of bench_ops")
    parser.add_argument("candidate", type=Path, help="CSV output of bench_ops")
    args = parser.parse_args()
    baseline = read_run(args.baseline)
    candidate = read_run(args.candidate)
    for key in baseline.keys() - candidate.keys():
        print(f"{' '.join(key)} is only in {args.baseline}", file=sys.stderr)
    for key in candidate.keys() - baseline.keys():
        print(f"{' '.join(key)} is only in {args.candidate}", file=sys.stderr)
    print_table(compare(baseline, candidate))


if __name__ == "__main__":
    main()
