#!/bin/bash
# Verifier. Runs in a fresh container built from tests/Dockerfile; the only
# input from the trial is the trace collected from the runtime sidecar.
#
# It writes reward 0 first and never uses `set -e`, so a failing check gives
# reward 0. When the grader itself cannot grade (missing trace, simulator or
# judge failure), grade.py removes the reward files and exits nonzero, so the
# trial ends as an error instead of a silent 0.
mkdir -p /logs/verifier
rm -f /logs/verifier/reward.json
echo 0 > /logs/verifier/reward.txt

python3 /tests/grade.py \
  --contract /tests/contract.json \
  --trace /crm/out/trace.json \
  --out_dir /logs/verifier
status=$?
if [[ "${status}" -ne 0 ]]; then
  rm -f /logs/verifier/reward.json /logs/verifier/reward.txt
fi
exit "${status}"
