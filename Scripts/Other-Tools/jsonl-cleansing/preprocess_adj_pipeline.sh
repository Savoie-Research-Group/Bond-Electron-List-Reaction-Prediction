#!/bin/bash
#
# preprocess_adj_pipeline.sh
#
# Preprocessing pipeline for reaction prediction data.
# Converts raw JSONL to compressed adjacency list format.
#
# Steps:
#   1. Convert raw JSONL to compressed adjacency list (jsonl_to_adj_list.py)
#   2. Filter by metal count and pair count (filter_adj_list.py)
#   3. Clean up to keep only prompt and response (clean_jsonl.py)
#
# Usage:
#   ./preprocess_adj_pipeline.sh <input_dir> <output_dir> [options]
#
# Examples:
#   # Basic preprocessing
#   ./preprocess_adj_pipeline.sh ./raw_data ./processed_data
#
#   # Multi-class mode
#   ./preprocess_adj_pipeline.sh ./raw_data ./processed_data --multi-class
#
#   # With filtering
#   ./preprocess_adj_pipeline.sh ./raw_data ./processed_data --min-metals 1 --max-metals 2 --max-pairs 4
#
# Options:
#   --multi-class         Multi-class mode (no P|N prefix in response)
#   --min-metals N        Minimum metal atoms (default: no filter)
#   --max-metals N        Maximum metal atoms (default: no filter)
#   --max-pairs N         Maximum reactive pairs (default: no filter)
#   --filter-invalid-bonds  Filter examples with invalid bond orders
#   --keep-intermediate   Keep intermediate files for debugging
#   --dry-run             Show what would be done without executing
#

set -e  # Exit on error

# =============================================================================
# Configuration
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Default settings
MULTI_CLASS=false
MIN_METALS=""
MAX_METALS=""
MAX_PAIRS=""
FILTER_INVALID_BONDS=false
FILTER_INVALID_TRANSITIONS=false
KEEP_INTERMEDIATE=false
DRY_RUN=false

# =============================================================================
# Parse Arguments
# =============================================================================

usage() {
    echo "Usage: $0 <input_dir> <output_dir> [options]"
    echo ""
    echo "Options:"
    echo "  --multi-class                Multi-class mode (no P|N prefix)"
    echo "  --min-metals N               Minimum metal atoms"
    echo "  --max-metals N               Maximum metal atoms"
    echo "  --max-pairs N                Maximum reactive pairs"
    echo "  --filter-invalid-bonds       Filter invalid bond orders in graph"
    echo "  --filter-invalid-transitions Filter invalid bond orders in response"
    echo "  --keep-intermediate          Keep intermediate files"
    echo "  --dry-run                    Show commands without executing"
    echo ""
    echo "Examples:"
    echo "  $0 ./raw ./processed"
    echo "  $0 ./raw ./processed --multi-class"
    echo "  $0 ./raw ./processed --min-metals 1 --max-metals 2 --max-pairs 4"
    exit 1
}

if [[ $# -lt 2 ]]; then
    usage
fi

INPUT_DIR="$1"
OUTPUT_DIR="$2"
shift 2

while [[ $# -gt 0 ]]; do
    case "$1" in
        --multi-class)
            MULTI_CLASS=true
            shift
            ;;
        --min-metals)
            MIN_METALS="$2"
            shift 2
            ;;
        --max-metals)
            MAX_METALS="$2"
            shift 2
            ;;
        --max-pairs)
            MAX_PAIRS="$2"
            shift 2
            ;;
        --filter-invalid-bonds)
            FILTER_INVALID_BONDS=true
            shift
            ;;
        --filter-invalid-transitions)
            FILTER_INVALID_TRANSITIONS=true
            shift
            ;;
        --keep-intermediate)
            KEEP_INTERMEDIATE=true
            shift
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        -h|--help)
            usage
            ;;
        *)
            echo "Unknown option: $1"
            usage
            ;;
    esac
done

# =============================================================================
# Validation
# =============================================================================

if [[ ! -d "$INPUT_DIR" ]]; then
    echo "Error: Input directory does not exist: $INPUT_DIR"
    exit 1
fi

# Check for required scripts
REQUIRED_SCRIPTS=(
    "1-jsonl_to_adj_list.py"
    "2-filter_adj_list.py"
    "3-clean_jsonl.py"
)

for script in "${REQUIRED_SCRIPTS[@]}"; do
    if [[ ! -f "$SCRIPT_DIR/$script" ]]; then
        echo "Error: Required script not found: $SCRIPT_DIR/$script"
        exit 1
    fi
done

# Check for input files
SPLITS="train val test"
found_any=false
for split in $SPLITS; do
    if [[ -f "$INPUT_DIR/${split}.jsonl" ]]; then
        found_any=true
    else
        echo "Warning: $INPUT_DIR/${split}.jsonl not found"
    fi
done

if [[ "$found_any" == false ]]; then
    echo "Error: No input files found in $INPUT_DIR"
    exit 1
fi

# =============================================================================
# Setup
# =============================================================================

run_cmd() {
    if [[ "$DRY_RUN" == true ]]; then
        echo "[DRY-RUN] $*"
    else
        echo "[RUNNING] $*"
        "$@"
    fi
}

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Create temp directory for intermediate files
TEMP_DIR="$OUTPUT_DIR/.tmp_preprocessing"
mkdir -p "$TEMP_DIR"

cleanup() {
    if [[ "$KEEP_INTERMEDIATE" == false ]] && [[ -d "$TEMP_DIR" ]]; then
        rm -rf "$TEMP_DIR"
    fi
}
trap cleanup EXIT

# =============================================================================
# Build filter arguments
# =============================================================================

FILTER_ARGS=""
if [[ -n "$MIN_METALS" ]]; then
    FILTER_ARGS="$FILTER_ARGS --min-metals $MIN_METALS"
fi
if [[ -n "$MAX_METALS" ]]; then
    FILTER_ARGS="$FILTER_ARGS --max-metals $MAX_METALS"
fi
if [[ -n "$MAX_PAIRS" ]]; then
    FILTER_ARGS="$FILTER_ARGS --max-pairs $MAX_PAIRS"
fi
if [[ "$FILTER_INVALID_BONDS" == true ]]; then
    FILTER_ARGS="$FILTER_ARGS --filter-invalid-bonds"
fi
if [[ "$FILTER_INVALID_TRANSITIONS" == true ]]; then
    FILTER_ARGS="$FILTER_ARGS --filter-invalid-transitions"
fi

# Check if any filtering is requested
DO_FILTER=false
if [[ -n "$MIN_METALS" ]] || [[ -n "$MAX_METALS" ]] || [[ -n "$MAX_PAIRS" ]] || [[ "$FILTER_INVALID_BONDS" == true ]] || [[ "$FILTER_INVALID_TRANSITIONS" == true ]]; then
    DO_FILTER=true
fi

# =============================================================================
# Processing Pipeline
# =============================================================================

echo "============================================================"
echo "PREPROCESSING PIPELINE (Compressed Adjacency List)"
echo "============================================================"
echo "Input:       $INPUT_DIR"
echo "Output:      $OUTPUT_DIR"
echo "Multi-class: $MULTI_CLASS"
echo "Min metals:  ${MIN_METALS:-no filter}"
echo "Max metals:  ${MAX_METALS:-no filter}"
echo "Max pairs:   ${MAX_PAIRS:-no filter}"
echo "Filter invalid bonds:       $FILTER_INVALID_BONDS"
echo "Filter invalid transitions: $FILTER_INVALID_TRANSITIONS"
echo "============================================================"
echo ""

for split in $SPLITS; do
    INPUT_FILE="$INPUT_DIR/${split}.jsonl"
    
    if [[ ! -f "$INPUT_FILE" ]]; then
        echo "Skipping $split (file not found)"
        continue
    fi
    
    echo "=========================================="
    echo "Processing: $split"
    echo "=========================================="
    
    CURRENT="$INPUT_FILE"
    
    # -------------------------------------------------------------------------
    # Step 1: Convert to compressed adjacency list
    # -------------------------------------------------------------------------
    NEXT="$TEMP_DIR/${split}_step1_adj.jsonl"
    echo ""
    echo "Step 1: Convert to compressed adjacency list..."
    
    ADJ_ARGS=""
    if [[ "$MULTI_CLASS" == true ]]; then
        ADJ_ARGS="--multi-class"
    fi
    
    run_cmd python "$SCRIPT_DIR/1-jsonl_to_adj_list.py" "$CURRENT" "$NEXT" $ADJ_ARGS
    
    CURRENT="$NEXT"
    
    # -------------------------------------------------------------------------
    # Step 1b: Remove NONE responses (multi-class mode only)
    # -------------------------------------------------------------------------
    if [[ "$MULTI_CLASS" == true ]]; then
        NEXT="$TEMP_DIR/${split}_step1b_no_none.jsonl"
        echo ""
        echo "Step 1b: Remove non-reactive entries (response=NONE)..."
        
        if [[ "$DRY_RUN" == true ]]; then
            echo "[DRY-RUN] grep -v '\"response\":\"NONE\"' $CURRENT > $NEXT"
        else
            BEFORE=$(wc -l < "$CURRENT")
            grep -v '"response":\s*"NONE"' "$CURRENT" > "$NEXT" || true
            AFTER=$(wc -l < "$NEXT")
            echo "  Filtered: $BEFORE -> $AFTER examples (removed $((BEFORE - AFTER)) non-reactive)"
        fi
        
        CURRENT="$NEXT"
    fi
    
    # -------------------------------------------------------------------------
    # Step 2: Filter (optional)
    # -------------------------------------------------------------------------
    if [[ "$DO_FILTER" == true ]]; then
        NEXT="$TEMP_DIR/${split}_step2_filtered.jsonl"
        echo ""
        echo "Step 2: Apply filters..."
        
        run_cmd python "$SCRIPT_DIR/2-filter_adj_list.py" "$CURRENT" \
            $FILTER_ARGS \
            -o "$NEXT" \
            --no-stats
        
        # Count filtered
        if [[ "$DRY_RUN" == false ]]; then
            BEFORE=$(wc -l < "$CURRENT")
            AFTER=$(wc -l < "$NEXT")
            echo "  Filtered: $BEFORE -> $AFTER examples (kept $(echo "scale=1; $AFTER * 100 / $BEFORE" | bc)%)"
        fi
        
        CURRENT="$NEXT"
    else
        echo ""
        echo "Step 2: Skip filtering (no filter options specified)"
    fi
    
    # -------------------------------------------------------------------------
    # Step 3: Clean up (keep only prompt and response)
    # -------------------------------------------------------------------------
    NEXT="$TEMP_DIR/${split}_step3_clean.jsonl"
    echo ""
    echo "Step 3: Clean up (keep only prompt and response)..."
    
    run_cmd python "$SCRIPT_DIR/3-clean_jsonl.py" "$CURRENT" "$NEXT" --keep zip_path direction
    
    CURRENT="$NEXT"
    
    # -------------------------------------------------------------------------
    # Final: Copy to output
    # -------------------------------------------------------------------------
    FINAL="$OUTPUT_DIR/${split}.jsonl"
    echo ""
    echo "Final: Copying to $FINAL"
    
    run_cmd cp "$CURRENT" "$FINAL"
    
    # Count lines
    if [[ "$DRY_RUN" == false ]]; then
        LINES=$(wc -l < "$FINAL")
        echo "  -> $LINES examples"
    fi
    
    echo ""
done

# =============================================================================
# Summary
# =============================================================================

echo "============================================================"
echo "PIPELINE COMPLETE"
echo "============================================================"
echo ""
echo "Output files:"
for split in $SPLITS; do
    OUTPUT_FILE="$OUTPUT_DIR/${split}.jsonl"
    if [[ -f "$OUTPUT_FILE" ]]; then
        LINES=$(wc -l < "$OUTPUT_FILE")
        SIZE=$(du -h "$OUTPUT_FILE" | cut -f1)
        echo "  $OUTPUT_FILE: $LINES examples ($SIZE)"
    fi
done

if [[ "$KEEP_INTERMEDIATE" == true ]]; then
    echo ""
    echo "Intermediate files kept in: $TEMP_DIR"
fi

echo ""
echo "Next steps:"
echo "  1. Review output: head -1 $OUTPUT_DIR/train.jsonl | python -m json.tool"
echo "  2. Check stats: python filter_adj_list.py $OUTPUT_DIR/train.jsonl"
echo "  3. Start training!"

