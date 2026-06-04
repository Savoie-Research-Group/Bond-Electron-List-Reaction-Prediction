#!/bin/bash
# launch_unbundle.sh — run unbundle on every batch with max 10 concurrent tmux windows

MAX_CONCURRENT=10
SESSION="unbundle_processor"
SCRIPT_PATH="$(realpath merge_bundles_status.py)"

if [ ! -f "$SCRIPT_PATH" ]; then
    echo "❌ merge_bundles_status.py not found in current directory!"
    exit 1
fi

cd batches || { echo "❌ Cannot cd into batches/ — run split_batches.sh first"; exit 1; }

# Get sorted list of batch folders
mapfile -t batch_dirs < <(find . -maxdepth 1 -type d -name 'batch_*' | sort -V)

if [ ${#batch_dirs[@]} -eq 0 ]; then
    echo "❌ No batch directories found."
    exit 1
fi

echo "Starting tmux session '$SESSION' — max $MAX_CONCURRENT concurrent batches"

# Start detached session with a control window that stays alive
tmux new-session -d -s "$SESSION" "echo 'Control window — all batches will appear here'; sleep infinity"

for batch_path in "${batch_dirs[@]}"; do
    # Throttle: wait until we have a free slot
    while true; do
        num_windows=$(tmux list-windows -t "$SESSION" 2>/dev/null | wc -l)
        if [ "$num_windows" -lt $((MAX_CONCURRENT + 1)) ]; then
            break
        fi
        sleep 5
    done

    batch_name=$(basename "$batch_path")
    full_batch_path="$(realpath "$batch_path")"

    # Launch in new tmux window (self-kills when done)
    tmux new-window -t "$SESSION" -n "$batch_name" "
        cd '$full_batch_path' &&
        echo '=== STARTING $batch_name ===' &&
        python '$SCRIPT_PATH' unbundle &&
        echo '=== COMPLETED $batch_name ===' &&
        sleep 3 &&
        tmux kill-window -t '$SESSION:$batch_name' 2>/dev/null || true
    "

    echo "Launched → $batch_name"
    sleep 1   # gentle stagger
done

echo "🎉 All $(( ${#batch_dirs[@]} )) batches launched!"
echo "Monitor live progress:   tmux attach -t $SESSION"
echo "Detach anytime: Ctrl+B then D"
echo "When finished, only the control window remains."
echo "Kill session when done:  tmux kill-session -t $SESSION"

