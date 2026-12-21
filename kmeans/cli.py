"""CLI for kmeans (stdlib only)."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

from kmeans.kmeans import KMeans, KMeansError, silhouette_score


def _load_csv(path):
    if not os.path.isfile(path):
        raise KMeansError(f"file not found: {path}")
    points = []
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        for line_no, row in enumerate(reader, start=1):
            if not row or all(not cell.strip() for cell in row):
                continue
            values = []
            for cell in row:
                try:
                    values.append(float(cell))
                except ValueError:
                    if line_no == 1:
                        values = None  # header row
                        break
                    raise KMeansError(f"line {line_no}: non-numeric value {cell!r}")
            if values is None:
                continue
            points.append(values)
    if not points:
        raise KMeansError(f"no numeric rows found in {path}")
    return points


def _load_features(text):
    points = []
    for part in text.split(";"):
        part = part.strip()
        if not part:
            continue
        values = []
        for cell in part.split(","):
            try:
                values.append(float(cell))
            except ValueError:
                raise KMeansError(f"invalid number {cell!r} in --features")
        if values:
            points.append(values)
    if not points:
        raise KMeansError("--features is empty")
    return points


def build_parser():
    parser = argparse.ArgumentParser(prog="kmeans", description="k-means clustering (k-means++, silhouette, k sweep).")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", default=None, help="CSV file with numeric columns")
    source.add_argument("--features", default=None, help='inline points "x,y;x,y;..."')
    parser.add_argument("--k", type=int, default=3, help="number of clusters; 0 = sweep min_k..max_k")
    parser.add_argument("--min-k", type=int, default=2)
    parser.add_argument("--max-k", type=int, default=8)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--n-init", type=int, default=1)
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        points = _load_csv(args.data) if args.data else _load_features(args.features)
        if args.k < 0:
            raise KMeansError("--k must be >= 0")
        model = KMeans(k=args.k, seed=args.seed, max_iter=args.max_iter, tol=args.tol,
                       n_init=args.n_init, min_k=args.min_k, max_k=args.max_k)
        model.fit(points)
        try:
            silhouette = silhouette_score(points, model.labels) if model.chosen_k >= 2 else None
        except KMeansError:
            silhouette = None
        payload = {
            "n": len(points),
            "k": model.chosen_k,
            "centroids": [[round(v, 6) for v in row] for row in model.centroids],
            "labels": model.labels,
            "inertia": model.inertia_,
            "silhouette": silhouette,
            "history": model.history,
        }
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(f"n={payload['n']} k={payload['k']} inertia={payload['inertia']:.6g}"
                  + (f" silhouette={silhouette:.4f}" if silhouette is not None else ""))
            for index, centroid in enumerate(payload["centroids"]):
                members = model.labels.count(index)
                coords = ", ".join(f"{v:.4g}" for v in centroid)
                print(f"  cluster {index}: n={members} center=({coords})")
            if model.history:
                for item in model.history:
                    sil = f"{item['silhouette']:.4f}" if item["silhouette"] is not None else "n/a"
                    print(f"  k={item['k']}: inertia={item['inertia']:.6g} silhouette={sil}")
        return 0
    except (KMeansError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
