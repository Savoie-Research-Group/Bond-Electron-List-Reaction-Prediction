#!/bin/bash
homedir=$(pwd)
#for rxn in MT; do
for rxn in All-20 All-50 All-100 MT MI OA RE CH BXA TM; do
#for rxn in All-20 All-50 All-100; do
  for run in {0..9}; do
  #for run in greedy; do # for temp = 0.0, need to change the job file
    for batch in aa ab ac ad ae af ag ah ai aj ak al; do
      mkdir -p $rxn/$run/$batch/
      cp pred-temp.job batch_predict.py $rxn/$run/$batch/
      cd $rxn/$run/$batch/
      sed -i 's/PART/'$batch'/g' pred-temp.job
      sed -i 's/XXX/'$rxn'/g' pred-temp.job
      sed -i "s/xxx/${rxn,,}/g" pred-temp.job
      sed -i 's/RUN/'$run'/g' pred-temp.job
      #sbatch pred-temp.job
      echo "Prepared $rxn $run $batch"
      cd $homedir
    done
  done
done

