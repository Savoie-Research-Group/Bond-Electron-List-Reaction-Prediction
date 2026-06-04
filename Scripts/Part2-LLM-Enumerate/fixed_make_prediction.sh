#!/bin/bash
homedir=$(pwd)

# Loop 1: All reaction types
for rxn in All-20 All-50 All-100 MT MI OA RE CH BXA TM; do

  # Logic A: Determine MODE based on rxn name
  if [[ "$rxn" == All-* ]]; then
      mode="multiclass"
  else
      mode="rxnclass"
  fi

  # Loop 2: Runs 0-9 AND greedy
  for run in {0..9} greedy; do

    # 1. If All-*, skip greedy
    if [[ "$rxn" == All-* ]] && [[ "$run" == "greedy" ]]; then
        continue
    fi

    # 2. If NOT All-*, skip non-greedy (numbers)
    if [[ "$rxn" != All-* ]] && [[ "$run" != "greedy" ]]; then
        continue
    fi

    # Logic B: Determine TEMPERATURE based on run
    if [[ "$run" == "greedy" ]]; then
        temp="0.0"
    else
        temp="0.7"
    fi

    # Loop 3: Batches
    for batch in aa ab ac ad ae af ag ah ai aj ak al; do
      
      # Setup directory
      work_dir="$rxn/$run/$batch"
      mkdir -p "$work_dir"
      cp pred-temp.job batch_predict.py "$work_dir/"
      
      cd "$work_dir" || exit

      pwd
      # --- Perform Replacements ---
      # 1. Standard replacements
      sed -i "s/PART/$batch/g" pred-temp.job
      sed -i "s/XXX/$rxn/g" pred-temp.job
      sed -i "s/xxx/${rxn,,}/g" pred-temp.job # Lowercase rxn
      sed -i "s/RUN/$run/g" pred-temp.job

      # 2. Logic-based replacements (New)
      sed -i "s/MODETYPE/$mode/g" pred-temp.job
      sed -i "s/TEMPVAL/$temp/g" pred-temp.job

      sbatch pred-temp.job
      echo "Prepared: $rxn | Run: $run (Temp: $temp) | Mode: $mode | Batch: $batch"
      
      cd "$homedir"
    done
  done
done

