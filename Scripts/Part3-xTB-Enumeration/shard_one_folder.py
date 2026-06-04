#!/usr/bin/env python3
import os
import zlib
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
import sys

# ====================== CONFIG ======================
# Run like: python3 shard_one_folder.py /path/to/combined/fd
if len(sys.argv) < 2:
    print("Usage: python3 shard_one_folder.py /path/to/combined/XX")
    sys.exit(1)

SRC_DIR   = sys.argv[1].rstrip('/')
DEST_BASE = "/groups/bsavoie2/GoldDIGR-Enumeration/Round-1-Negatives/combined/"
NUM_WORKERS = 12          # safe even if you run 3–4 of these jobs at once
# ===================================================

def setup_shards():
    for i in range(256):
        os.makedirs(os.path.join(DEST_BASE, f"{i:02x}"), exist_ok=True)

def get_shard(filename):
    # BETTER HASH: entire filename → near-perfect even distribution
    h = zlib.crc32(filename.encode('utf-8'))
    return f"{(h % 256):02x}"

def move_file(file_path):
    filename = os.path.basename(file_path)
    shard = get_shard(filename)
    dest = os.path.join(DEST_BASE, shard, filename)
    try:
        os.rename(file_path, dest)
        return None
    except Exception as e:
        return f"ERROR {filename}: {e}"

def main():
    print(f"=== Sharding single folder started ===")
    print(f"Source : {SRC_DIR}")
    print(f"Target : {DEST_BASE}00/ … ff/  (using full-filename hash)")

    setup_shards()

    # Snapshot the source folder first (safe)
    print("Scanning source folder...")
    with os.scandir(SRC_DIR) as entries:
        files = [
            entry.path
            for entry in entries
            if entry.is_file() and entry.name.endswith('.tar.gz')
        ]

    total = len(files)
    print(f"Files to move: {total:,}")

    if total == 0:
        print("Folder already empty.")
        return

    print(f"Starting move with {NUM_WORKERS} workers...")
    errors = []

    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        for result in tqdm(
            executor.map(move_file, files, chunksize=1000),
            total=total,
            desc="Moving",
            unit="files"
        ):
            if result:
                errors.append(result)

    print("\n=== Finished this folder ===")
    if errors:
        print(f"{len(errors)} errors occurred.")
        for e in errors[:10]:
            print(e)
    else:
        print("✅ All files from this folder successfully re-sharded!")

    # Optional: remove the now-empty source folder
    '''
    try:
        os.rmdir(SRC_DIR)
        print(f"Removed empty folder: {SRC_DIR}")
    except OSError:
        pass  # still had other files or permission issue
    '''
if __name__ == "__main__":
    main()

