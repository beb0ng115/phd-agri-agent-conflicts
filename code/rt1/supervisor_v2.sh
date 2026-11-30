#!/bin/zsh
# Supervisor for RT1 LLM runs: checks every 10 minutes, logs progress, restarts a
# runner that died with jobs left, and stops everything if cost or parse failures
# go out of bounds. Exits when no runner is alive and no jobs are left.
#
# Usage: supervisor.sh <python> <log> "<cases> <plan> <results> <workers> <budget>" [more run specs...]
PY=$1; LOG=$2; shift 2
RUNS=("$@")
INTERVAL=${SUPERVISOR_INTERVAL:-600}
HERE=${0:A:h}

stats() {  # prints: n cost parse_rate errors (only rows whose model is in the plan)
  python3 - "$1" "$2" <<'EOF'
import json, sys
models = {q["model"] for q in json.load(open(sys.argv[2]))}
n = c = ok = err = 0
try:
    for l in open(sys.argv[1]):
        r = json.loads(l)
        if r.get("model") not in models:
            continue
        n += 1; c += r.get("cost", 0) or 0
        ok += r.get("parsed") is not None; err += bool(r.get("error"))
except FileNotFoundError:
    pass
print(n, round(c, 2), round(ok / n, 3) if n else 1.0, err)
EOF
}

while true; do
  alive=0; left=0
  for spec in "${RUNS[@]}"; do
    set -- ${=spec}; cases=$1; plan=$2; res=$3; workers=$4; budget=$5
    read n cost pr err <<< "$(stats $res $plan)"
    total=$(python3 -c "
import json; c=[json.loads(l) for l in open('$cases')]; p=json.load(open('$plan'))
print(sum(q['reps'] for q in p for x in c if x['view']==q['view'] and x['ctx']==q['ctx'] and all(x.get(k) in v for k,v in q.get('where',{}).items())))")
    running=$(pgrep -f "llm_runner.py $cases" | wc -l | tr -d ' ')
    echo "$(date '+%F %T') $(basename $(dirname $res)) done=$n/$total cost=\$$cost parsed=$pr errors=$err runner_alive=$running" >> $LOG
    if (( $(echo "$pr < 0.85 && $n > 50" | bc) )); then
      echo "$(date '+%F %T') STOP: parse rate $pr too low for $res" >> $LOG; pkill -f "llm_runner.py $cases"; continue
    fi
    if (( $(echo "$cost > $budget" | bc) )); then
      echo "$(date '+%F %T') STOP: budget reached for $res" >> $LOG; pkill -f "llm_runner.py $cases"; continue
    fi
    if (( running > 0 )); then alive=1; fi
    if (( n < total )); then
      left=1
      if (( running == 0 )); then
        echo "$(date '+%F %T') RESTART runner for $res" >> $LOG
        (cd $HERE && $PY -I llm_runner.py $cases $plan $res --workers $workers --budget $budget >> ${res%.jsonl}.restart.log 2>&1 &)
        alive=1
      fi
    fi
  done
  if (( alive == 0 && left == 0 )); then echo "$(date '+%F %T') ALL DONE" >> $LOG; exit 0; fi
  sleep $INTERVAL
done
