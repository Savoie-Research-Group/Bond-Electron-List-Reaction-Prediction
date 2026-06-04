#!/usr/bin/env python3
import os
import zlib
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
import sys

# ==================== EDIT THESE TWO LINES ONLY ====================
SRC_DIR   = "/groups/bsavoie2/GoldDIGR-Enumeration/Round-1-Negatives/Zhao_CRC_SSM-IRC-bundled/merged_results/"   # ← CHANGE THIS
DEST_BASE = "/groups/bsavoie2/GoldDIGR-Enumeration/Round-1-Negatives/combined/"
NUM_WORKERS = 8
# =================================================================

def setup_shards():
    for i in range(256):
        os.makedirs(os.path.join(DEST_BASE, f"{i:02x}"), exist_ok=True)

def get_shard(filename):
    prefix = filename[:8].encode('utf-8')
    h = zlib.crc32(prefix)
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
    print(f"=== Moving from {SRC_DIR} to shards started ===")
    setup_shards()
    print("256 shards ready.")

    print("Scanning source directory and building file list...")
    with os.scandir(SRC_DIR) as entries:
        files = [
            entry.path
            for entry in entries
            if entry.is_file() and entry.name.endswith('.tar.gz')
        ]

    total = len(files)
    print(f"Files to move: {total:,}")

    if total == 0:
        print("No files left — already done!")
        return

    print(f"Starting parallel moves with {NUM_WORKERS} workers...")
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

    print("\n=== Finished ===")
    if errors:
        print(f"{len(errors)} errors. First 10:")
        for e in errors[:10]:
            print(e)
    else:
        print("✅ All files moved successfully!")

if __name__ == "__main__":
    main()

