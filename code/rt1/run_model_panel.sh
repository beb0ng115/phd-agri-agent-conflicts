#!/bin/zsh
# Validation across models (pre-registered 27 Nov 2026). Runs each model of the panel in turn; stops at the spend cap.
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${PY:-python3}"
A=$ROOT/data/agc2024/raw/ts/autonomous_greenhouse_challenge4_timeseries/timeseries
O=$ROOT/data/agc2024/rt1_opt/validation_models
CAP=5
cd $ROOT/code/rt1
mkdir -p $O
spent() { $PY -I -c "
import glob, json
t=0.0
for f in glob.glob('$O/**/calls*.jsonl', recursive=True):
    if f.endswith('.prompts.jsonl'): continue
    for l in open(f):
        try: t+=json.loads(l).get('cost') or 0
        except Exception: pass
print(round(t,3))"; }
for pair in "llama33 or:meta-llama/llama-3.3-70b-instruct" "gemma27 or:google/gemma-3-27b-it" "qwen or:qwen/qwen3-235b-a22b-2507" "gemini or:google/gemini-2.5-flash" "gpt41mini or:openai/gpt-4.1-mini"; do
  tag=${pair%% *}; model=${pair#* }
  s=$(spent); echo "$(date '+%H:%M') start $tag; spent so far $s"
  if (( s > CAP )); then echo "cap reached before $tag"; break; fi
  mkdir -p $O/$tag
  if [[ $tag != qwen ]]; then
    $PY -I system.py $A spec/agc_irrigation_spec_v0.yaml $O/$tag run "--configs=PRIM $tag seed1" --subset=all > $O/$tag/run_seed1.log 2>&1
  fi
  $PY -I system.py $A spec/agc_irrigation_spec_v0.yaml $O/$tag/odd run "--configs=PRIM $tag seed2,PRIM $tag seed3,VIEW P $tag,VIEW W $tag,VIEW PW $tag" --subset=holdout > $O/$tag/run_odd.log 2>&1
  if [[ $tag != qwen && $tag != gemini ]]; then
    $PY -I plan_sample.py $A $O/$tag/plans $model $tag 1 > $O/$tag/run_plans.log 2>&1
  fi
  echo "$(date '+%H:%M') done $tag; spent $(spent)"
done
echo "ALL DONE; spent $(spent)"
