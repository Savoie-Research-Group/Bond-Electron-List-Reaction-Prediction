#!/bin/bash
homedir=$(pwd)
#for rxn in MT; do
for rxn in BXA TM MI OA RE CH MT All-20 All-50 All-100; do
#for rxn in All-20 All-50 All-100; do
  for run in {0..9}; do
  #for run in greedy; do # for temp = 0.0, need to change the job file
    for batch in aa ab ac ad ae af ag ah ai aj ak al; do
      if [ ! -f /scratch/gilbreth/li1724/ReactiveSite/All-GoldDIGR/JSONL/output/$rxn-$run-$batch-GOLD-R1-predictions.jsonl ]; then
        echo "NOT FOUND $rxn $run $batch"
        cd $rxn/$run/$batch/
        #sbatch pred-temp.job
	cd $homedir
      else
        cd $rxn/$run/$batch/
        if grep -q "Input/output error" *.err  ; then
	  echo "$rxn/$run/$batch/"
	  sbatch pred-temp.job
	fi
	cd $homedir
      fi

      #echo "Checked $rxn $run $batch"
      cd $homedir
    done
  done
done

