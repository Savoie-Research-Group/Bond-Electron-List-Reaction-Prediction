#!/bin/bash
# Submit all binary hierarchical jobs (one per reaction class) on NEW_FILTERED_DATA.
cd "$(dirname "$0")"
for script in data_bxa.sh data_ch.sh data_mi.sh data_mt.sh data_oa.sh data_re.sh data_tm.sh; do
  echo "Submitting $script"
  qsub "$script"
done
