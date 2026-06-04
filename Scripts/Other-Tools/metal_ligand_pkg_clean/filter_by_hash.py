#!/usr/bin/env python3
"""
filter_by_hash.py — Filter a JSONL file by removing reactions that already
exist in one or more reference JSONL files, based on ``reaction_hash``
and/or Weisfeiler-Leman graph hashes.

Usage:
    # Remove by reaction_hash only (original behaviour)
    python filter_by_hash.py results_hashed.jsonl --exclude existing.jsonl \
        -o results_novel.jsonl

    # Also remove by WL graph hash (reactant + product pair)
    python filter_by_hash.py results_hashed.jsonl --exclude existing.jsonl \
        --wl-hash -o results_novel.jsonl

    # Exclude from multiple reference files
    python filter_by_hash.py results_hashed.jsonl \
        --exclude existing_1.jsonl existing_2.jsonl \
        --wl-hash -o results_novel.jsonl

When --wl-hash is enabled:
  - WL hashes are computed per connected component (subgraph) from BEL
    for both exclude and input records.  This handles multi-molecular
    systems correctly — a metal complex with a counterion produces a
    sorted list of per-component hashes rather than one whole-graph hash.
  - Exclude files need ``reactant_graph`` or ``reactant_bel`` fields.
  - A reaction is removed if it matches on reaction_hash OR on the
    (reactant_wl_hashes, product_wl_hashes) pair.
  - Computed WL hashes are added to kept output records as sorted lists.

Exclude file formats supported:
  - Pipeline output (has reaction_hash, reactant_bel, product_bel)
  - Existing dataset (has reactant_graph, product_graph, reactant_wl_hash,
    product_wl_hash; may lack reaction_hash)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Set, Tuple


def load_hashes(
    paths: list[Path],
    load_wl: bool = False,
    save_exclude_hashes: Optional[Path] = None,
) -> Tuple[Set[str], Set[Tuple[Tuple[str, ...], Tuple[str, ...]]], int, int, int]:
    """Load reaction_hash values (and optionally recompute subgraph WL pairs) from JSONL files.

    If save_exclude_hashes is provided, writes each exclude record with
    reactant_wl_hashes / product_wl_hashes added (all original keys kept).
    """
    if load_wl:
        from wl_hash import wl_hashes_from_bel, wl_hashes_and_graphs_from_bel

    rxn_hashes: Set[str] = set()
    wl_pairs: Set[Tuple[Tuple[str, ...], Tuple[str, ...]]] = set()
    n_records = 0
    n_has_rxn = 0
    n_has_wl = 0
    n_wl_errors = 0

    fh_save = save_exclude_hashes.open("w") if save_exclude_hashes else None

    try:
        for p in paths:
            with p.open() as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        if fh_save:
                            fh_save.write(line + "\n")
                        continue

                    n_records += 1

                    h = rec.get("reaction_hash")
                    if h:
                        rxn_hashes.add(h)
                        n_has_rxn += 1

                    if load_wl:
                        r_bel = rec.get("reactant_bel") or rec.get("reactant_graph", "")
                        p_bel = rec.get("product_bel") or rec.get("product_graph", "")
                        if r_bel and p_bel:
                            try:
                                if fh_save:
                                    r_results = wl_hashes_and_graphs_from_bel(r_bel)
                                    p_results = wl_hashes_and_graphs_from_bel(p_bel)
                                    r_hashes = tuple(h for h, _ in r_results)
                                    p_hashes = tuple(h for h, _ in p_results)
                                    rec["reactant_wl_hashes"] = [h for h, _ in r_results]
                                    rec["reactant_graphs"] = [g for _, g in r_results]
                                    rec["product_wl_hashes"] = [h for h, _ in p_results]
                                    rec["product_graphs"] = [g for _, g in p_results]
                                else:
                                    r_hashes = tuple(wl_hashes_from_bel(r_bel))
                                    p_hashes = tuple(wl_hashes_from_bel(p_bel))
                                wl_pairs.add((r_hashes, p_hashes))
                                n_has_wl += 1
                            except Exception:
                                n_wl_errors += 1

                    if fh_save:
                        fh_save.write(json.dumps(rec, ensure_ascii=False) + "\n")

    finally:
        if fh_save:
            fh_save.close()

    if load_wl and n_wl_errors:
        print(f"  [warn] {n_wl_errors} exclude records failed WL hashing",
              file=sys.stderr)
    if save_exclude_hashes:
        print(f"  Saved exclude records with WL hashes → {save_exclude_hashes}",
              file=sys.stderr)

    return rxn_hashes, wl_pairs, n_records, n_has_rxn, n_has_wl


def filter_jsonl(
    input_path: Path,
    exclude_rxn_hashes: Set[str],
    exclude_wl_pairs: Set[Tuple[Tuple[str, ...], Tuple[str, ...]]],
    output_path: Path,
    removed_path: Optional[Path] = None,
    use_wl: bool = False,
    require_classes: Optional[Set[str]] = None,
) -> None:
    # Lazy import — only needed when --wl-hash is used
    if use_wl:
        from wl_hash import wl_hashes_and_graphs_from_bel

    total = 0
    kept = 0
    removed_rxn = 0
    removed_wl = 0
    no_hash = 0
    skipped_class = 0
    wl_errors = 0

    fh_removed = removed_path.open("w") if removed_path else None

    try:
        with input_path.open() as fin, output_path.open("w") as fout:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                total += 1
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    fout.write(line + "\n")
                    continue

                # ---- Class pre-filter ----
                if require_classes is not None:
                    pos = set(rec.get("positive_classes") or [])
                    if not pos & require_classes:
                        skipped_class += 1
                        continue

                # ---- reaction_hash check ----
                h = rec.get("reaction_hash")
                if h and h in exclude_rxn_hashes:
                    removed_rxn += 1
                    if fh_removed:
                        rec["_removed_by"] = "reaction_hash"
                        fh_removed.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    continue

                # ---- WL hash check ----
                if use_wl and exclude_wl_pairs:
                    # Input can have reactant_bel or reactant_graph
                    r_bel = rec.get("reactant_bel") or rec.get("reactant_graph", "")
                    p_bel = rec.get("product_bel") or rec.get("product_graph", "")
                    if r_bel and p_bel:
                        try:
                            r_results = wl_hashes_and_graphs_from_bel(r_bel)
                            p_results = wl_hashes_and_graphs_from_bel(p_bel)
                            r_wl_list = tuple(h for h, _ in r_results)
                            p_wl_list = tuple(h for h, _ in p_results)
                        except Exception as exc:
                            wl_errors += 1
                            if wl_errors <= 5:
                                src = rec.get("parent_path") or rec.get("source_tar", "?")
                                print(f"  [warn] WL hash failed (line {total}): "
                                      f"{exc}  src={src}", file=sys.stderr)
                            r_wl_list = p_wl_list = None
                            r_results = p_results = None

                        if r_wl_list and p_wl_list:
                            if (r_wl_list, p_wl_list) in exclude_wl_pairs:
                                removed_wl += 1
                                if fh_removed:
                                    rec["_removed_by"] = "wl_hash"
                                    rec["reactant_wl_hashes"] = [h for h, _ in r_results]
                                    rec["reactant_graphs"] = [g for _, g in r_results]
                                    rec["product_wl_hashes"] = [h for h, _ in p_results]
                                    rec["product_graphs"] = [g for _, g in p_results]
                                    fh_removed.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                continue
                            # Attach computed hashes and graphs to output record
                            rec["reactant_wl_hashes"] = [h for h, _ in r_results]
                            rec["reactant_graphs"] = [g for _, g in r_results]
                            rec["product_wl_hashes"] = [h for h, _ in p_results]
                            rec["product_graphs"] = [g for _, g in p_results]

                if not h:
                    no_hash += 1

                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                kept += 1

    finally:
        if fh_removed:
            fh_removed.close()

    removed_total = removed_rxn + removed_wl
    print(f"\nFilter complete.", file=sys.stderr)
    print(f"  Input:    {total}", file=sys.stderr)
    if require_classes is not None:
        print(f"  Skipped:  {skipped_class}  (class not in {sorted(require_classes)})",
              file=sys.stderr)
    print(f"  Kept:     {kept}  (novel reactions)", file=sys.stderr)
    print(f"  Removed:  {removed_total}  (already in exclude set)", file=sys.stderr)
    if use_wl or removed_rxn:
        print(f"    by reaction_hash: {removed_rxn}", file=sys.stderr)
    if use_wl:
        print(f"    by WL hash pair:  {removed_wl}", file=sys.stderr)
    if no_hash:
        print(f"  No reaction_hash: {no_hash}  (kept; checked by WL only)"
              if use_wl else
              f"  No reaction_hash: {no_hash}  (passed through unfiltered)",
              file=sys.stderr)
    if wl_errors:
        print(f"  WL hash errors: {wl_errors}  (passed through unfiltered)",
              file=sys.stderr)
    print(f"  Output:   {output_path}", file=sys.stderr)
    if removed_path:
        print(f"  Removed:  {output_path.parent / removed_path.name}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(
        description="Filter JSONL by removing reactions present in exclude files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("input", type=Path, help="Input JSONL.")
    ap.add_argument(
        "--exclude", nargs="+", type=Path, required=True,
        help="Reference JSONL file(s) whose hashes to exclude.",
    )
    ap.add_argument(
        "-o", "--output", type=Path, default=None,
        help="Output JSONL.  Default: <input>_novel.jsonl",
    )
    ap.add_argument(
        "--classes", nargs="+", default=None,
        help="Only keep reactions classified as one of these classes "
             "(e.g. --classes TM BXA RE).  Checks positive_classes field.",
    )
    ap.add_argument(
        "--wl-hash", action="store_true",
        help="Also filter by Weisfeiler-Leman subgraph hash pairs.  "
             "WL hashes are computed per connected component from BEL "
             "for both exclude and input records.",
    )
    ap.add_argument(
        "--removed", type=Path, default=None,
        help="Write removed records to this JSONL file.  "
             "Each record gets a _removed_by field ('reaction_hash' or 'wl_hash').",
    )
    ap.add_argument(
        "--save-exclude-hashes", type=Path, default=None,
        help="Save exclude records with computed reactant_wl_hashes / "
             "product_wl_hashes added.  All original keys are kept.  "
             "Requires --wl-hash.",
    )
    args = ap.parse_args()

    out = args.output or args.input.with_name(args.input.stem + "_novel.jsonl")

    print(f"Loading exclude hashes from {len(args.exclude)} file(s)...", file=sys.stderr)
    if args.save_exclude_hashes and not args.wl_hash:
        ap.error("--save-exclude-hashes requires --wl-hash.")
    exclude_rxn, exclude_wl, n_rec, n_rxn, n_wl = load_hashes(
        args.exclude, load_wl=args.wl_hash,
        save_exclude_hashes=args.save_exclude_hashes,
    )
    print(f"  {n_rec} records read.", file=sys.stderr)
    print(f"  {len(exclude_rxn)} unique reaction_hash values.", file=sys.stderr)
    if args.wl_hash:
        print(f"  {len(exclude_wl)} unique WL subgraph hash pairs.", file=sys.stderr)

    # Warn if exclude file has no usable hashes
    if n_rxn == 0 and not args.wl_hash:
        print(f"\n  WARNING: exclude file(s) contain 0 reaction_hash values.",
              file=sys.stderr)
        print(f"  Nothing will be filtered!  Did you mean to use --wl-hash?",
              file=sys.stderr)

    if args.wl_hash and n_wl == 0:
        print(f"\n  WARNING: --wl-hash enabled but 0 WL pairs computed from "
              f"exclude file(s).", file=sys.stderr)
        print(f"  Exclude files need reactant_graph/reactant_bel and "
              f"product_graph/product_bel fields.", file=sys.stderr)

    filter_jsonl(
        args.input, exclude_rxn, exclude_wl, out,
        removed_path=args.removed,
        use_wl=args.wl_hash,
        require_classes=set(args.classes) if args.classes else None,
    )


if __name__ == "__main__":
    main()

