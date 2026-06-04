import os
import tarfile
import json
import glob
import sys
import argparse

def print_progress(iteration, total, prefix='', suffix='', length=50, fill='█'):
    """Terminal progress bar."""
    if total == 0:
        return
    percent = ("{0:.1f}").format(100 * (iteration / float(total)))
    filled_length = int(length * iteration // total)
    bar = fill * filled_length + '-' * (length - filled_length)
    sys.stdout.write(f'\r{prefix} |{bar}| {percent}% {suffix}')
    sys.stdout.flush()
    if iteration == total: 
        print()

def unbundle_mode():
    """Mode 1: Extract bundles and merge bundle_summary.json"""
    merged_summary = {
        "summary_type": "merged_bundles",
        "total_reactions": 0,
        "processed": 0,
        "succeeded": 0,
        "failed": 0,
        "results": []
    }
    
    bundle_files = glob.glob("bundle_*_results.tar.gz")
    total_files = len(bundle_files)
    
    if total_files == 0:
        print("No bundle files found matching the pattern 'bundle_*_results.tar.gz'.")
        return

    print(f"Found {total_files} bundle(s). Starting extraction and merging...\n")
    print_progress(0, total_files, prefix='Progress:', suffix='Complete')

    for i, bundle_path in enumerate(bundle_files):
        try:
            with tarfile.open(bundle_path, "r:gz") as tar:
                for member in tar.getmembers():
                    if member.name == "bundle_summary.json":
                        f = tar.extractfile(member)
                        if f is not None:
                            data = json.load(f)
                            
                            merged_summary["total_reactions"] += data.get("total_reactions", 0)
                            merged_summary["processed"] += data.get("processed", 0)
                            merged_summary["succeeded"] += data.get("succeeded", 0)
                            merged_summary["failed"] += data.get("failed", 0)
                            merged_summary["results"].extend(data.get("results", []))
                    else:
                        tar.extract(member, path=".")
                        
        except Exception as e:
            print(f"\nError processing {bundle_path}: {e}")

        print_progress(i + 1, total_files, prefix='Progress:', suffix='Complete')

    output_file = "merged_bundle_summary.json"
    with open(output_file, "w") as out_f:
        json.dump(merged_summary, out_f, indent=2)

    print(f"\nFinished! Extracted all job results and saved merged data to '{output_file}'.")


def summarize_mode():
    """Mode 2: Read unbundled job archives and merge workflow_status.json"""
    merged_summary = {
        "summary_type": "merged_job_statuses",
        "total_processed": 0,
        "status_counts": {},
        "results": []
    }
    
    # Grab all results tarballs, EXCLUDING the bundles
    all_files = glob.glob("*_results.tar.gz")
    result_files = [f for f in all_files if not f.startswith("bundle_")]
    total_files = len(result_files)
    
    if total_files == 0:
        print("No job result files found matching '*_results.tar.gz' (excluding bundles).")
        return

    print(f"Found {total_files} individual job archive(s). Starting status extraction...\n")
    print_progress(0, total_files, prefix='Progress:', suffix='Complete')

    for i, result_path in enumerate(result_files):
        # Extract the job ID from the file stem (e.g., 182974_results.tar.gz -> 182974)
        job_id = result_path.replace("_results.tar.gz", "")
        status = "unknown"
        
        try:
            with tarfile.open(result_path, "r:gz") as tar:
                # Search for workflow_status.json robustly, handling slight path variations
                status_file = None
                for member in tar.getmembers():
                    if member.name.endswith("workflow_status.json"):
                        status_file = member
                        break
                
                if status_file:
                    f = tar.extractfile(status_file)
                    if f is not None:
                        data = json.load(f)
                        status = data.get("status", "unknown")
                else:
                    status = "missing_status_file"
                    
        except Exception as e:
            print(f"\nError processing {result_path}: {e}")
            status = "error_reading_archive"

        # Update dictionaries
        merged_summary["results"].append({"job_id": job_id, "status": status})
        merged_summary["total_processed"] += 1
        
        # Dynamically count whatever statuses are encountered
        merged_summary["status_counts"][status] = merged_summary["status_counts"].get(status, 0) + 1

        print_progress(i + 1, total_files, prefix='Progress:', suffix='Complete')

    output_file = "merged_job_status.json"
    with open(output_file, "w") as out_f:
        json.dump(merged_summary, out_f, indent=2)

    print(f"\nFinished! Saved merged status data to '{output_file}'.")
    print("\n--- Status Breakdown ---")
    for stat, count in merged_summary["status_counts"].items():
        print(f"  {stat}: {count}")
    print("------------------------")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tool to process and merge computational chemistry results.")
    parser.add_argument("mode", choices=["unbundle", "summarize"], 
                        help="Choose 'unbundle' to process bundle_*_results.tar.gz files, or 'summarize' to check individual *_results.tar.gz files.")
    
    args = parser.parse_args()
    
    if args.mode == "unbundle":
        unbundle_mode()
    elif args.mode == "summarize":
        summarize_mode()

