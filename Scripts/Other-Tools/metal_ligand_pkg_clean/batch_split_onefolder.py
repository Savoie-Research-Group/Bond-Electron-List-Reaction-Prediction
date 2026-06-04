#!/usr/bin/env python3
"""
batch_split.py — Split tar.gz files into chunks and generate job scripts.

Two chunking modes:

  1) **By subfolder (--by-subfolder)**: each immediate subdirectory of the
     input folder becomes one chunk/job.  Natural for sharded data layouts::

       python batch_split.py /data/shards --by-subfolder -j sge

  2) **By count (-n N)**: discover all tar.gz files and split into N equal
     chunks, regardless of directory structure::

       python batch_split.py /data/all_tars -n 50 -j sge

This creates:
    <work_dir>/
        chunks/
            chunk_0000.txt  ...  chunk_NNNN.txt   (one tar.gz path per line)
        results/                                   (filled by jobs)
        run_sge.sh  |  run_slurm.sh  |  run_shell.sh
        merge.sh

Then:
    qsub  rxn_classify_jobs/run_sge.sh        # SGE
    sbatch rxn_classify_jobs/run_slurm.sh     # SLURM
    bash   rxn_classify_jobs/run_shell.sh     # shell
    # after all jobs finish:
    bash   rxn_classify_jobs/merge.sh
"""
from __future__ import annotations

import argparse
import math
import os
import stat
from pathlib import Path
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Discovery helpers
# ---------------------------------------------------------------------------

def discover_targz(input_dirs: List[Path]) -> List[Path]:
    """Find all .tar.gz files under the given paths."""
    files: List[Path] = []
    for p in input_dirs:
        p = p.resolve()
        if p.is_file() and p.name.endswith(".tar.gz"):
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.rglob("*.tar.gz")))
        else:
            print(f"  [skip] {p}")
    return files


def discover_subfolders(root: Path) -> List[Tuple[str, List[Path]]]:
    """
    Return [(subfolder_name, [tar.gz paths, ...]), ...] for every
    immediate subdirectory of *root* that contains at least one tar.gz.
    """
    root = root.resolve()
    results: List[Tuple[str, List[Path]]] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        tars = sorted(child.rglob("*.tar.gz"))
        if tars:
            results.append((child.name, tars))
    return results


# ---------------------------------------------------------------------------
# Chunk writing
# ---------------------------------------------------------------------------

def write_chunks_by_count(files: List[Path], chunk_dir: Path, n_chunks: int) -> List[Path]:
    """Split file list into n_chunks text files."""
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunk_size = math.ceil(len(files) / n_chunks)
    chunk_paths: List[Path] = []
    for i in range(n_chunks):
        start = i * chunk_size
        end = start + chunk_size
        subset = files[start:end]
        if not subset:
            break
        cp = chunk_dir / f"chunk_{i:04d}.txt"
        cp.write_text("\n".join(str(f) for f in subset) + "\n")
        chunk_paths.append(cp)
    return chunk_paths


def write_chunks_by_subfolder(
    subfolders: List[Tuple[str, List[Path]]],
    chunk_dir: Path,
) -> List[Path]:
    """One chunk file per subfolder (shard)."""
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunk_paths: List[Path] = []
    for i, (name, tars) in enumerate(subfolders):
        cp = chunk_dir / f"chunk_{i:04d}.txt"
        cp.write_text("\n".join(str(f) for f in tars) + "\n")
        chunk_paths.append(cp)
    return chunk_paths


# ---------------------------------------------------------------------------
# Job script generators
# ---------------------------------------------------------------------------

def gen_slurm(
    chunk_paths: List[Path],
    work_dir: Path,
    pkg_dir: Path,
    time: str,
    mem: str,
    partition: str,
    conda_env: str,
) -> Path:
    """Generate a SLURM job array script."""
    n = len(chunk_paths)
    results_dir = work_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    script = f"""\
#!/bin/bash
#SBATCH --job-name=rxn_classify
#SBATCH --array=0-{n - 1}
#SBATCH --output={work_dir}/logs/job_%a.out
#SBATCH --error={work_dir}/logs/job_%a.err
#SBATCH --time={time}
#SBATCH --mem={mem}
#SBATCH --partition={partition}
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1

# ---- Setup ----
{f'conda activate {conda_env}' if conda_env else '# (no conda env specified)'}
export PYTHONPATH="{pkg_dir}:$PYTHONPATH"

IDX=$(printf "%04d" $SLURM_ARRAY_TASK_ID)
CHUNK="{work_dir}/chunks/chunk_${{IDX}}.txt"
OUT="{results_dir}/results_${{IDX}}.jsonl"
DUP="{results_dir}/dupes_${{IDX}}.jsonl"

if [ ! -f "$CHUNK" ]; then
    echo "Chunk file $CHUNK not found, exiting."
    exit 0
fi

echo "Processing chunk $IDX: $(wc -l < "$CHUNK") tar.gz files"
python3 "{pkg_dir}/batch_classify.py" \\
    --chunk-file "$CHUNK" \\
    --pkg-dir "{pkg_dir}" \\
    -o "$OUT" \\
    -d "$DUP"
echo "Chunk $IDX done."
"""
    (work_dir / "logs").mkdir(parents=True, exist_ok=True)
    out_path = work_dir / "run_slurm.sh"
    out_path.write_text(script)
    return out_path


def gen_sge(
    chunk_paths: List[Path],
    work_dir: Path,
    pkg_dir: Path,
    time: str,
    queue: str,
    pe_slots: int,
    conda_env: str,
) -> Path:
    """Generate an SGE task array script."""
    n = len(chunk_paths)
    results_dir = work_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    script = f"""\
#!/bin/bash
#$ -N rxn_classify
#$ -t 1-{n}
#$ -o {work_dir}/logs/job_$TASK_ID.out
#$ -e {work_dir}/logs/job_$TASK_ID.err
#$ -l h_rt={time}
#$ -q {queue}
#$ -pe smp {pe_slots}
#$ -cwd
#$ -S /bin/bash

# ---- Setup ----
{f'conda activate {conda_env}' if conda_env else '# (no conda env specified)'}
export PYTHONPATH="{pkg_dir}:$PYTHONPATH"

# SGE $SGE_TASK_ID is 1-based; chunk files are 0-based
IDX=$(printf "%04d" $(($SGE_TASK_ID - 1)))
CHUNK="{work_dir}/chunks/chunk_${{IDX}}.txt"
OUT="{results_dir}/results_${{IDX}}.jsonl"
DUP="{results_dir}/dupes_${{IDX}}.jsonl"

if [ ! -f "$CHUNK" ]; then
    echo "Chunk file $CHUNK not found, exiting."
    exit 0
fi

echo "Processing chunk $IDX: $(wc -l < "$CHUNK") tar.gz files"
python3 "{pkg_dir}/batch_classify.py" \\
    --chunk-file "$CHUNK" \\
    --pkg-dir "{pkg_dir}" \\
    -o "$OUT" \\
    -d "$DUP"
echo "Chunk $IDX done."
"""
    (work_dir / "logs").mkdir(parents=True, exist_ok=True)
    out_path = work_dir / "run_sge.sh"
    out_path.write_text(script)
    return out_path


def gen_shell(
    chunk_paths: List[Path],
    work_dir: Path,
    pkg_dir: Path,
    max_parallel: int,
) -> Path:
    """Generate a shell script that runs chunks as background processes."""
    results_dir = work_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "logs").mkdir(parents=True, exist_ok=True)

    lines = [
        "#!/bin/bash",
        f'# Parallel batch classification — {len(chunk_paths)} chunks, max {max_parallel} at a time',
        f'export PYTHONPATH="{pkg_dir}:$PYTHONPATH"',
        "",
        f"RESULTS_DIR=\"{results_dir}\"",
        f"LOGS_DIR=\"{work_dir}/logs\"",
        f"PKG_DIR=\"{pkg_dir}\"",
        "",
        "RUNNING=0",
        "",
    ]

    for i, cp in enumerate(chunk_paths):
        idx = f"{i:04d}"
        lines.append(f"# ---- Chunk {idx} ----")
        lines.append(f'python3 "$PKG_DIR/batch_classify.py" \\')
        lines.append(f'    --chunk-file "{cp}" \\')
        lines.append(f'    --pkg-dir "$PKG_DIR" \\')
        lines.append(f'    -o "$RESULTS_DIR/results_{idx}.jsonl" \\')
        lines.append(f'    -d "$RESULTS_DIR/dupes_{idx}.jsonl" \\')
        lines.append(f'    > "$LOGS_DIR/job_{idx}.out" 2>&1 &')
        lines.append("")
        lines.append("RUNNING=$((RUNNING + 1))")
        lines.append(f"if [ $RUNNING -ge {max_parallel} ]; then")
        lines.append("    wait -n")
        lines.append("    RUNNING=$((RUNNING - 1))")
        lines.append("fi")
        lines.append("")

    lines.append("# Wait for all remaining jobs")
    lines.append("wait")
    lines.append(f'echo "All {len(chunk_paths)} chunks finished."')

    out_path = work_dir / "run_shell.sh"
    out_path.write_text("\n".join(lines) + "\n")
    out_path.chmod(out_path.stat().st_mode | stat.S_IEXEC)
    return out_path


def gen_merge_script(work_dir: Path, pkg_dir: Path) -> Path:
    """Generate a short merge script."""
    results_dir = work_dir / "results"
    script = f"""\
#!/bin/bash
# Merge all chunk results into a single deduplicated output.
export PYTHONPATH="{pkg_dir}:$PYTHONPATH"

python3 "{pkg_dir}/batch_merge.py" \\
    "{results_dir}" \\
    -o "{work_dir}/results_merged.jsonl" \\
    -d "{work_dir}/duplicates_merged.jsonl"
"""
    out_path = work_dir / "merge.sh"
    out_path.write_text(script)
    out_path.chmod(out_path.stat().st_mode | stat.S_IEXEC)
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Split tar.gz files into chunks and generate job scripts.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument(
        "inputs", nargs="+", type=Path,
        help="Directories or tar.gz files to discover.",
    )

    # Chunking mode (mutually exclusive)
    chunk_group = ap.add_mutually_exclusive_group()
    chunk_group.add_argument(
        "-n", "--num-chunks", type=int, default=None,
        help="Split all tar.gz files into N equal chunks.",
    )
    chunk_group.add_argument(
        "--by-subfolder", action="store_true",
        help="Each immediate subdirectory (shard) of the input becomes one chunk/job.",
    )

    ap.add_argument(
        "-j", "--job-type", choices=["slurm", "sge", "shell"], default="sge",
        help="Job script type.  Default: sge",
    )
    ap.add_argument(
        "--work-dir", type=Path, default=Path("rxn_classify_jobs"),
        help="Working directory for chunks, results, logs.  Default: rxn_classify_jobs/",
    )
    ap.add_argument(
        "--pkg-dir", type=Path, default=None,
        help="Directory containing batch_classify.py and checker scripts.  "
             "Default: same directory as this script.",
    )
    # SLURM options
    ap.add_argument("--time", default="4:00:00", help="SLURM/SGE wall time.  Default: 4:00:00")
    ap.add_argument("--mem", default="4G", help="SLURM memory.  Default: 4G")
    ap.add_argument("--partition", default="standby", help="SLURM partition.  Default: standby")
    ap.add_argument("--conda-env", default="", help="Conda env to activate in jobs.")
    # SGE options
    ap.add_argument("--queue", default="long", help="SGE queue.  Default: long")
    ap.add_argument("--pe-slots", type=int, default=1, help="SGE parallel env slots.  Default: 1")
    # Shell options
    ap.add_argument("--max-parallel", type=int, default=8,
                    help="Max parallel background processes for shell mode.  Default: 8")

    args = ap.parse_args()
    pkg_dir = (args.pkg_dir or Path(__file__).resolve().parent).resolve()
    work_dir = args.work_dir.resolve()
    chunk_dir = work_dir / "chunks"

    # ---- Discover & chunk ----
    if args.by_subfolder:
        if len(args.inputs) != 1 or not args.inputs[0].is_dir():
            ap.error("--by-subfolder requires exactly one input directory.")
        root = args.inputs[0].resolve()
        subfolders = discover_subfolders(root)
        if not subfolders:
            print(f"No subdirectories with tar.gz files found in {root}")
            return
        total_files = sum(len(tars) for _, tars in subfolders)
        print(f"Found {len(subfolders)} subfolders with {total_files} total tar.gz files:")
        for name, tars in subfolders:
            print(f"  {name:>30s}:  {len(tars)} files")
        chunk_paths = write_chunks_by_subfolder(subfolders, chunk_dir)
    else:
        files = discover_targz(args.inputs)
        if not files:
            print("No tar.gz files found.  Nothing to do.")
            return
        n_chunks = args.num_chunks or 50
        n_chunks = min(n_chunks, len(files))
        print(f"Found {len(files)} tar.gz files.")
        print(f"Splitting into {n_chunks} chunks (~{math.ceil(len(files)/n_chunks)} files each).")
        chunk_paths = write_chunks_by_count(files, chunk_dir, n_chunks)

    print(f"Wrote {len(chunk_paths)} chunk files to {chunk_dir}/")

    # ---- Generate job script ----
    if args.job_type == "slurm":
        script = gen_slurm(chunk_paths, work_dir, pkg_dir,
                           args.time, args.mem, args.partition, args.conda_env)
        print(f"\nSLURM script: {script}")
        print(f"  Submit with:   sbatch {script}")
    elif args.job_type == "sge":
        script = gen_sge(chunk_paths, work_dir, pkg_dir,
                         args.time, args.queue, args.pe_slots, args.conda_env)
        print(f"\nSGE script: {script}")
        print(f"  Submit with:   qsub {script}")
    else:
        script = gen_shell(chunk_paths, work_dir, pkg_dir, args.max_parallel)
        print(f"\nShell script: {script}")
        print(f"  Run with:      bash {script}")

    # ---- Generate merge script ----
    merge = gen_merge_script(work_dir, pkg_dir)
    print(f"Merge script: {merge}")
    print(f"  After jobs finish:  bash {merge}")


if __name__ == "__main__":
    main()

