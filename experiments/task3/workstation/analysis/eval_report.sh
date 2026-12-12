#!/bin/bash
# Failure analysis + formal coverage compare for the evaluations of one run.
# Usage: eval_report.sh <run> <training dataset store name> <label> [<label> ...]
#   e.g. eval_report.sh task3_act_robust100_v1 task3_robust100_v1 id_te public_te id_chunk
# The store must exist: verification/formal_v1/stores/<name> for the baseline, verification/<name>/stores/<name> otherwise.
set -uo pipefail
run=$1; dataset=$2; shift 2
R=/mnt/d/IsaacSim/Task3
E=$R/evaluation/$run
A=$E/analysis
PROJECT=/home/user/physical_final/physical-ai26-course-project
PY=$PROJECT/.venv/bin/python
mkdir -p $A
cases=()
logs=()
for label in "$@"; do
  [ -f "$E/$label/episodes.jsonl" ] || { echo "[skip] $label: no episodes.jsonl"; continue; }
  cp "$E/$label/trace.jsonl" "$A/$label.trace.jsonl"
  cp "$E/$label/episodes.jsonl" "$A/${label}_episodes.jsonl"
  cases+=("$label")
  logs+=("$E/$label/episodes.jsonl")
done
[ ${#cases[@]} -gt 0 ] || exit 1
joined=$(IFS=,; echo "${cases[*]}")
(cd /tmp && CUDA_VISIBLE_DEVICES= $PY -I $R/diagnose_long/analyze_traces.py --dir $A --cases "$joined" --out $A/failure_analysis.json > $A/failure_analysis.txt 2>&1)
grep '^{' $A/failure_analysis.txt | $PY -c "
import json, sys
for line in sys.stdin:
    s = json.loads(line)
    print(s['case'], s['success'], 'stages', s['failure_stage'], 'in_box_end', s['blocks_in_box_at_end'])
"
store=$R/verification/$dataset/stores/$dataset
[ -d "$store" ] || store=$R/verification/formal_v1/stores/$dataset
cd $PROJECT
for i in "${!cases[@]}"; do
  CUDA_VISIBLE_DEVICES= $PY scripts/store.py compare --store "$store" --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl \
    --rollout-log "${logs[$i]}" --format text --no-save > "$A/compare_${cases[$i]}.log" 2>&1
  echo "== compare ${cases[$i]}"
  grep -E '^In distribution|^  success [0-9]' "$A/compare_${cases[$i]}.log" | head -6
done
