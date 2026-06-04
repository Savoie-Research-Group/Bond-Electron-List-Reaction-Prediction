#!/usr/bin/env python3
from __future__ import annotations
"""
Frame-focused YARP processor for .h5 archives.

For each input *.h5 (acting as a mini filesystem with /files/* entries), this script:
  1) Verifies required inputs exist: finished_first.xyz, finished_last.xyz, finished_irc.trj
  2) Determines TS labeling:
     - If ts_final_geometry.xyz exists inside the .h5, label it as TS and the sibling  <stem>.xyz as initial-TS
     - Else, use the sibling <stem>.xyz as TS
  3) Produces a results shard per input: <stem>.results.h5 next to the input
     - Writes:
       /meta (attrs): schema_version, generator, yarp_version, created_at, input_sha256s
       /sources/<label>/frame/<idx>/{adj, be, elements, labels, metal_e, attrs}
       /status/checklist : small JSON table as a dataset tracking completion
  4) Is idempotent & resumable: it checks whether each frame output exists & passes cheap validation before recomputing.

Unit of analysis: ONE FRAME ⇒ ONE YARPECULE. No connectivity splitting.
"""

import argparse, sys, io, os, json, hashlib, datetime, tempfile, csv
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
import h5py  # HDF5 read/write

# Your helpers (assumed available in env)
from metal_ligand.yarp_helpers import silent_yarpecule, labelled_matrix

SCHEMA_VERSION = 1
GENERATOR_NAME = "yarp_h5_results_builder"
YARP_VERSION_ATTR = "unknown"  # if you can import a version string, plug it here

METALS = {
    "Li","Na","K","Rb","Cs","Fr","Be","Mg","Ca","Sr","Ba","Ra",
    "Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn",
    "Y","Zr","Nb","Mo","Tc","Ru","Rh","Pd","Ag","Cd",
    "La","Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg",
    "Ce","Pr","Nd","Pm","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu",
    "Th","Pa","U","Np","Pu","Am","Cm","Bk","Cf","Es","Fm","Md","No","Lr",
    "B","Si","Ge","As","Sb","Te","Po","Al","Ga","In","Sn","Tl","Pb","Bi"
}

REQUIRED_FILES = [
    "finished_first.xyz",
    "finished_last.xyz",
    "finished_irc.trj",
]

# -------------------------------
# Parsing utilities (text → frames)
# -------------------------------

def _sha256_bytes(b: bytes) -> str:
    h = hashlib.sha256(); h.update(b); return h.hexdigest()

def _to_text(b) -> str:
    if isinstance(b, (bytes, bytearray)):
        return b.decode("utf-8", errors="replace")
    # h5py may return numpy scalar of dtype=object/bytes
    try:
        return bytes(b).decode("utf-8", errors="replace")
    except Exception:
        return str(b)


def parse_xyz_text_frames(text: str) -> List[Tuple[List[str], np.ndarray]]:
    """Parse XYZ/TRJ-style text containing one or more frames.
    Returns a list of (elements, coords[n,3]) per frame. Robust to blank/comment lines.
    """
    lines = text.splitlines()
    i = 0
    frames: List[Tuple[List[str], np.ndarray]] = []
    nlines = len(lines)
    while i < nlines:
        # skip blanks
        while i < nlines and lines[i].strip() == "":
            i += 1
        if i >= nlines:
            break
        # try integer atom count header
        try:
            n = int(lines[i].strip())
        except Exception:
            # fallback: treat remaining as a single frame (no header)
            elems, coords = [], []
            for line in lines[i:]:
                parts = line.split()
                if len(parts) < 4:
                    continue
                e = parts[0]
                try:
                    x, y, z = map(float, parts[1:4])
                except Exception:
                    continue
                elems.append(e)
                coords.append([x, y, z])
            if elems:
                frames.append((elems, np.asarray(coords, float)))
            break
        i += 1  # move to comment line
        # comment line (optional)
        if i < nlines:
            i += 1
        # read n atom lines
        elems, coords = [], []
        for _ in range(max(n, 0)):
            if i >= nlines:
                break
            parts = lines[i].split(); i += 1
            if len(parts) < 4:
                continue
            e = parts[0]
            try:
                x, y, z = map(float, parts[1:4])
            except Exception:
                continue
            elems.append(e)
            coords.append([x, y, z])
        if elems:
            frames.append((elems, np.asarray(coords, float)))
    return frames


def yarpecule_from_frame(elems: List[str], coords: np.ndarray):
    """Create yarpecule using a temp XYZ (keeps existing helper API)."""
    with tempfile.NamedTemporaryFile("w", suffix=".xyz", delete=False) as tf:
        tf.write(f"{len(elems)}\n\n")
        for e, (x, y, z) in zip(elems, coords):
            tf.write(f"{e} {x:.10f} {y:.10f} {z:.10f}\n")
        tf.flush()
        tmp = Path(tf.name)
    try:
        y = silent_yarpecule(tmp, canon=False)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
    return y

# -------------------------------
# H5 I/O helpers
# -------------------------------

def h5_get_file_bytes(h5: h5py.File, relpath: str) -> bytes | None:
    key = f"files/{relpath}"
    if key not in h5:
        return None
    dset = h5[key]
    data = dset[()]
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    # could be numpy arrays of uint8 or object
    try:
        return bytes(data)
    except Exception:
        # last resort: string
        return str(data).encode("utf-8", errors="replace")


def ensure_group(h: h5py.File, path: str) -> h5py.Group:
    cur = h
    for part in Path(path).parts:
        if part == "/":
            continue
        if part not in cur:
            cur = cur.create_group(part)
        else:
            cur = cur[part]
    return cur


def write_frame_payload(g: h5py.Group,
                        adj: np.ndarray,
                        be: np.ndarray,
                        elements: List[str],
                        labels: List[str],
                        meta: Dict[str, Any]):
    # Overwrite or create datasets
    if "adj" in g: del g["adj"]
    if "be" in g: del g["be"]
    if "elements" in g: del g["elements"]
    if "labels" in g: del g["labels"]
    # metal_e stored as a small JSON attribute for simplicity
    g.create_dataset("adj", data=adj.astype(np.int32), compression="gzip")
    g.create_dataset("be",  data=be.astype(np.int32),  compression="gzip")
    dt = h5py.string_dtype(encoding="utf-8")
    g.create_dataset("elements", data=np.array(elements, dtype=dt))
    g.create_dataset("labels",   data=np.array(labels,   dtype=dt))
    # attributes
    for k, v in meta.items():
        try:
            g.attrs[k] = v
        except TypeError:
            g.attrs[k] = json.dumps(v)


def cheap_validate_frame(g: h5py.Group, n_atoms: int) -> bool:
    try:
        if "adj" not in g or "be" not in g or "elements" not in g or "labels" not in g:
            return False
        adj = g["adj"]; be = g["be"]
        if adj.shape != (n_atoms, n_atoms) or be.shape != (n_atoms, n_atoms):
            return False
        if g["elements"].shape[0] != n_atoms or g["labels"].shape[0] != n_atoms:
            return False
        return True
    except Exception:
        return False

def _append_jsonl_line(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as jf:
        json.dump(rec, jf, separators=(",", ":"))
        jf.write("\n")

def _load_jsonl_index(path: Path) -> dict:
    """Return a dict {(label, frame): last_record_dict} by scanning the JSONL once."""
    idx = {}
    if not path.exists():
        return idx
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                key = (rec.get("label"), int(rec.get("frame", -1)))
                idx[key] = rec
            except Exception:
                continue
    return idx

def _write_h5_from_record(hout, rec: dict):
    """Create/overwrite datasets under /sources/<label>/frame/<frame> from a JSONL record."""
    label = rec["label"]; frame = int(rec["frame"])
    grp = ensure_group(hout, f"sources/{label}/frame/{frame:05d}")
    adj = np.asarray(rec["adjacency"], dtype=np.int32)
    be  = np.asarray(rec["bond_electrons"], dtype=np.int32)
    elements = [str(x) for x in rec["elements"]]
    labels   = [str(x) for x in rec["labels"]]
    meta = rec.get("meta", {})
    write_frame_payload(grp, adj=adj, be=be, elements=elements, labels=labels, meta=meta)

def _build_clean_payload(source_str: str,
                         labels: list[str],
                         elements: list[str],
                         adj_i: np.ndarray,
                         be_i: np.ndarray) -> dict:
    """
    Build clean.json-style payload:
      {
        "source": "<label>/frame_00000",
        "atoms": [{"id": "C0", "el": "C", "e": 0}, ...],
        "bonds": [{"i": "C0", "j": "C1", "order": 2}, ...]
      }
    """
    n = int(adj_i.shape[0])
    atoms = [{"id": labels[k], "el": str(elements[k]), "e": int(be_i[k, k])} for k in range(n)]
    bonds = []
    for i in range(n):
        for j in range(i + 1, n):
            if int(adj_i[i, j]) > 0:
                bonds.append({"i": labels[i], "j": labels[j], "order": int(be_i[i, j])})
    return {"source": source_str, "atoms": atoms, "bonds": bonds}


def _write_labelled_csv(path: Path, matrix: np.ndarray, labels: list[str]) -> None:
    """Write a labelled N×N CSV with header row/col using the given labels."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([""] + labels)
        for i, row in enumerate(matrix.astype(int)):
            w.writerow([labels[i]] + [int(x) for x in row.tolist()])

# -------------------------------
# Core processing logic
# -------------------------------

def process_one_h5(h5_path: Path, overwrite: bool = False, verbose: bool = True, export_sidecars: bool = False, 
        output_dir: Path | None = None, 
        checkpoint_jsonl: bool = False,
        rebuild_from_jsonl: bool = False
        ) -> Dict[str, Any]:
    """Process a single input .h5, producing <stem>.results.h5 next to it.
    Returns a summary dict: {processed: int, skipped: int, reason: str | None}
    """
    summary = {"processed": 0, "skipped": 0, "reason": None}

    out_path = h5_path.with_suffix("")  # drop .h5 to get the stem name
    # Choose destination directory: user-specified or input's parent
    dest_dir = output_dir if output_dir is not None else h5_path.parent
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_h5 = dest_dir / f"{out_path.name}.results.h5"
    ckpt_jsonl = dest_dir / f"{out_path.name}.results.jsonl"

    # folder for exported JSON/CSVs (human-inspectable sidecars)
    files_out_dir = (dest_dir / f"{out_path.name}.results") if export_sidecars else None

    jsonl_idx = _load_jsonl_index(ckpt_jsonl) if checkpoint_jsonl else {}

    # Open input
    try:
        hin = h5py.File(h5_path, "r")
    except Exception as e:
        summary["reason"] = f"failed to open: {e}"
        return summary

    # Gate: required files
    missing = [r for r in REQUIRED_FILES if f"files/{r}" not in hin]
    if missing:
        summary["reason"] = f"missing required: {missing}"
        hin.close()
        return summary

    # Read required inputs as bytes and SHA256
    blobs: Dict[str, bytes] = {}
    shas: Dict[str, str] = {}
    for name in REQUIRED_FILES:
        b = h5_get_file_bytes(hin, name)
        if b is None:
            summary["reason"] = f"cannot read bytes for {name}"
            hin.close(); return summary
        blobs[name] = b; shas[name] = _sha256_bytes(b)

    # TS determination
    has_ts_final = ("files/ts_final_geometry.xyz" in hin)
    original_ts_path = h5_path.with_suffix(".xyz")  # sibling 1B2C.xyz

    ts_sources: List[Tuple[str, str, bytes, str]] = []  # (label, origin, bytes, sha)

    if has_ts_final:
        b = h5_get_file_bytes(hin, "ts_final_geometry.xyz")
        if b is not None:
            ts_sources.append(("TS", "/files/ts_final_geometry.xyz", b, _sha256_bytes(b)))
        # initial-TS from sibling
        if original_ts_path.exists():
            b2 = original_ts_path.read_bytes()
            ts_sources.append(("initial-TS", original_ts_path.as_posix(), b2, _sha256_bytes(b2)))
        else:
            # Depending on policy, we can continue without initial-TS; here we just skip it
            if verbose:
                print(f"[warn] Missing sibling original TS: {original_ts_path}")
    else:
        # Use sibling as TS
        if original_ts_path.exists():
            b2 = original_ts_path.read_bytes()
            ts_sources.append(("TS", original_ts_path.as_posix(), b2, _sha256_bytes(b2)))
        else:
            summary["reason"] = f"missing TS: {original_ts_path}"
            hin.close(); return summary

    # Prepare/open output
    mode = "w" if overwrite or (not out_h5.exists()) else "r+"
    if verbose:
        print(f"[results] using: {out_h5}  mode={mode}  exists={out_h5.exists()}")
    try:
        hout = h5py.File(out_h5, mode)
    except Exception as e:
        # results file likely corrupted → quarantine and recreate
        if mode != "w" and out_h5.exists():
            ts = datetime.datetime.utcnow().strftime("%Y%m%d%H%M%S")
            bad = out_h5.with_name(out_h5.name + f".corrupt.{ts}")
            try:
                out_h5.replace(bad)
                if verbose:
                    print(f"[recover] quarantined corrupt results: {bad}")
            except Exception:
                try:
                    out_h5.rename(bad)
                except Exception:
                    pass
        hout = h5py.File(out_h5, "w")   # start fresh
        # If we have a JSONL checkpoint, repopulate the new H5 right away
        if ckpt_jsonl.exists():
            if verbose:
                print(f"[recover] repopulating {out_h5} from {ckpt_jsonl}")
            for key, rec in _load_jsonl_index(ckpt_jsonl).items():
                _write_h5_from_record(hout, rec)
            hout.flush()

    # use `with hout:` block as before; if you had `with h5py.File(...) as hout`, wrap the body in:
    with hout:
        # meta
        meta = hout.require_group("meta")
        now = datetime.datetime.utcnow().isoformat() + "Z"
        meta.attrs["schema_version"] = SCHEMA_VERSION
        meta.attrs["generator"] = GENERATOR_NAME
        meta.attrs["yarp_version"] = YARP_VERSION_ATTR
        meta.attrs["created_at"] = now
        # record input sha256s
        for k, v in shas.items():
            meta.attrs[f"sha256:/files/{k}"] = v

        # status table (simple JSON blob keyed by expected item path)
        status = hout.require_group("status")
        checklist = status.require_dataset("checklist", shape=(1,), maxshape=(None,), dtype=h5py.string_dtype("utf-8"))
        # We'll overwrite at the end with a fresh JSON

        def save_item(label: str, frame_idx: int, elems: List[str], coords: np.ndarray, source_id: str, source_sha: str):
            nonlocal summary
            grp_path = f"sources/{label}/frame/{frame_idx:05d}"

            # ---- EARLY SKIP 1: on existing valid frame (fast resume; don't create groups) ----
            if not overwrite and grp_path in hout:
                g_existing = hout[grp_path]
                print(f"g_existing: {g_existing}")
            try:
                n_existing = int(g_existing["elements"].shape[0])
                if cheap_validate_frame(g_existing, n_atoms=n_existing):
                    return  # already done; skip compute
            except Exception:
                # Something's off (partial/corrupt) -> fall through and recompute
                pass
                exit

            # ---- EARLY SKIP 2: if JSONL already has a record for this frame (no need to compute) ----
            if not overwrite and checkpoint_jsonl and (label, frame_idx) in jsonl_idx:
                _write_h5_from_record(hout, jsonl_idx[(label, frame_idx)])
                summary["processed"] += 1  # count as (re)materialized
                hout.flush()
                return

            print(f"Currently checking sources/{label}/frame/{frame_idx:05d}")
            # Create/overwrite output group only now (after deciding to compute)
            g = ensure_group(hout, grp_path)

            # If requested, rebuild the entire results.h5 from JSONL and return
            if rebuild_from_jsonl:
                if verbose:
                    print(f"[rebuild] {out_h5} <= {ckpt_jsonl}")
                if ckpt_jsonl.exists():
                    with ckpt_jsonl.open() as f:
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                rec = json.loads(line)
                            except Exception:
                                continue
                            _write_h5_from_record(hout, rec)
                    hout.flush()
                    hin.close()
                    return {"processed": 0, "skipped": 0, "reason": None}
                else:
                    if verbose:
                        print(f"[rebuild] JSONL not found; proceeding with normal compute for {h5_path}")

            y = yarpecule_from_frame(elems, coords)
            elements_full = [e.capitalize() for e in y.elements]
            labels = [f"{sym}{k}" for k, sym in enumerate(elements_full)]
            adj_i = y.adj_mat.astype(np.int32)
            be_i = y.bond_mats[0].astype(np.int32)
            # metal electrons from diagonal
            metal_e = {labels[k]: int(be_i[k, k]) for k, sym in enumerate(elements_full) if sym in METALS}

            # Idempotent check
            if not overwrite and cheap_validate_frame(g, n_atoms=adj_i.shape[0]):
                return  # already good
            # Save
            write_frame_payload(
                g,
                adj=adj_i,
                be=be_i,
                elements=elements_full,
                labels=labels,
                meta={
                    "source_id": source_id,
                    "source_sha256": source_sha,
                    "num_atoms": int(adj_i.shape[0]),
                    "comment": label,
                },
            )
            # Checkpoint JSONL (heavy): append a full record so we can rebuild later
            if checkpoint_jsonl:
                rec = {
                    "label": label,
                    "frame": int(frame_idx),
                    "elements": elements_full,
                    "labels": labels,
                    "adjacency": adj_i.astype(int).tolist(),
                    "bond_electrons": be_i.astype(int).tolist(),
                    "meta": {
                        "source_id": source_id,
                        "source_sha256": source_sha,
                        "num_atoms": int(adj_i.shape[0]),
                        "comment": label,
                    },
                }
                _append_jsonl_line(ckpt_jsonl, rec)
            summary["processed"] += 1
            if export_sidecars:
                # ---- Emit clean JSON + labelled CSVs for this frame ----
                # files_out_dir/<label>/frame_00000.{json, *_adjacency.csv, *_bond_electrons.csv}
                frame_tag = f"frame_{frame_idx:05d}"
                source_str = f"{label}/{frame_tag}"

                base_dir = files_out_dir / label
                base_dir.mkdir(parents=True, exist_ok=True)

                # JSON (clean schema)
                payload = _build_clean_payload(
                    source_str=source_str,
                    labels=labels,
                    elements=elements_full,
                    adj_i=adj_i,
                    be_i=be_i,
                )
                json_path = (base_dir / frame_tag).with_suffix(".json")
                with json_path.open("w") as jf:
                    json.dump(payload, jf, separators=(",", ":"))

                # CSVs (labelled matrices)
                _write_labelled_csv(base_dir / f"{frame_tag}_adjacency.csv",      adj_i, labels)
                _write_labelled_csv(base_dir / f"{frame_tag}_bond_electrons.csv", be_i,  labels)

        # Process finished_first.xyz (frame 0)
        ff_text = _to_text(blobs["finished_first.xyz"]) \
            if isinstance(blobs["finished_first.xyz"], (bytes, bytearray)) else str(blobs["finished_first.xyz"]) 
        frames = parse_xyz_text_frames(ff_text)
        if not frames:
            hout.flush(); hin.close(); summary["reason"] = "failed to parse finished_first.xyz"; return summary
        save_item("finished_first", 0, frames[0][0], frames[0][1], "/files/finished_first.xyz", shas["finished_first.xyz"])

        # Process finished_last.xyz (frame 0)
        fl_text = _to_text(blobs["finished_last.xyz"]) \
            if isinstance(blobs["finished_last.xyz"], (bytes, bytearray)) else str(blobs["finished_last.xyz"]) 
        frames = parse_xyz_text_frames(fl_text)
        if not frames:
            hout.flush(); hin.close(); summary["reason"] = "failed to parse finished_last.xyz"; return summary
        save_item("finished_last", 0, frames[0][0], frames[0][1], "/files/finished_last.xyz", shas["finished_last.xyz"])

        # Process TS variants
        for label, origin, bts, sha in ts_sources:
            ts_text = _to_text(bts)
            frames = parse_xyz_text_frames(ts_text)
            if not frames:
                if verbose:
                    print(f"[warn] failed to parse {label} from {origin}")
                continue
            save_item(label, 0, frames[0][0], frames[0][1], origin, sha)

        # Process all frames from finished_irc.trj
        irc_text = _to_text(blobs["finished_irc.trj"]) \
            if isinstance(blobs["finished_irc.trj"], (bytes, bytearray)) else str(blobs["finished_irc.trj"]) 
        irc_frames = parse_xyz_text_frames(irc_text)
        for idx, (elems, coords) in enumerate(irc_frames):
            save_item("finished_irc", idx, elems, coords, "/files/finished_irc.trj", shas["finished_irc.trj"])

        # Update checklist/status JSON
        # Build expected list for quick inspection
        expected = {
            "finished_first": [0],
            "finished_last": [0],
            "finished_irc": list(range(len(irc_frames))),
        }
        if any(lbl == "TS" for lbl, *_ in ts_sources):
            expected.setdefault("TS", [0])
        if any(lbl == "initial-TS" for lbl, *_ in ts_sources):
            expected.setdefault("initial-TS", [0])

        # Serialize minimal status
        checklist_json = json.dumps({
            "schema_version": SCHEMA_VERSION,
            "expected": expected,
            "updated_at": now,
        })
        # store as a single-element dataset (overwrite)
        del status["checklist"]
        status.create_dataset("checklist", data=np.array([checklist_json], dtype=h5py.string_dtype("utf-8")))
        hout.flush()

    hin.close()
    return summary

# -------------------------------
# CLI
# -------------------------------

def main():
    ap = argparse.ArgumentParser(description="Build per-frame YARP results for input .h5 archives (resumable)")
    ap.add_argument("paths", nargs="+", help="Input .h5 files or directories to scan for *.h5")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing results datasets")
    ap.add_argument("--quiet", action="store_true", help="Reduce logging")
    ap.add_argument("--export-sidecars", action="store_true",
                help="Write per-frame JSON/CSV sidecars next to <stem>.results.h5 (OFF by default)")
    ap.add_argument("-o", "--output-dir", type=Path,
                help="Directory where <stem>.results.h5 will be written (default: next to input .h5)")
    ap.add_argument("--checkpoint-jsonl", action="store_true",
                help="Append a full per-frame record to <stem>.results.jsonl (heavy; can rebuild H5 without recompute)")
    ap.add_argument("--rebuild-from-jsonl", action="store_true",
                help="(No compute) Rebuild <stem>.results.h5 entirely from <stem>.results.jsonl if present")

    args = ap.parse_args()

    inputs: List[Path] = []
    for p in args.paths:
        P = Path(p).resolve()
        if P.is_dir():
            inputs.extend(sorted(P.rglob("*.h5")))
        elif P.is_file() and P.suffix.lower() == ".h5":
            inputs.append(P)
        else:
            print(f"[warn] skipping non-h5 path: {P}")

    if not inputs:
        print("No input .h5 files found.", file=sys.stderr)
        sys.exit(1)

    total = {"processed": 0, "skipped": 0, "errors": 0}
    for h5p in inputs:
        if not args.quiet:
            print(f"[run] {h5p}")
        try:
            s = process_one_h5(h5p, overwrite=args.overwrite, verbose=(not args.quiet), 
                    export_sidecars=args.export_sidecars, 
                    output_dir=args.output_dir,
                    checkpoint_jsonl=args.checkpoint_jsonl,
                    rebuild_from_jsonl=args.rebuild_from_jsonl)
            if s.get("reason"):
                total["errors"] += 1
                if not args.quiet:
                    print(f"  -> error: {s['reason']}")
            else:
                total["processed"] += s.get("processed", 0)
                total["skipped"] += s.get("skipped", 0)
        except KeyboardInterrupt:
            print("Interrupted.")
            raise
        except Exception as e:
            total["errors"] += 1
            print(f"  -> exception: {e}")

    if not args.quiet:
        print(json.dumps(total, indent=2))

if __name__ == "__main__":
    main()

