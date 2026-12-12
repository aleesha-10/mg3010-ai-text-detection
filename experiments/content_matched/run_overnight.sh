#!/usr/bin/env bash
# Overnight generation supervisor (2026-12-12). Every hour, re-runs the resumable generator for the
# two main training generators and one Gemma (held-out) attempt, in parallel (separate cache files).
# Each pass skips everything already cached and stops a generator cleanly on a daily-quota error, so
# re-running hourly = "stop when quotas hit, resume after they reset". Ends when gpt_oss_120b and
# qwen3_27b have all 888 calls (296 sources x 3 levels) and gemma4_31b has 180 test calls, or after
# MAX_HOURS. Progress goes to logs/overnight_supervisor.log (+ one log per pass).
# Usage (from experiments/content_matched):  bash run_overnight.sh
cd "$(dirname "$0")"
MAX_HOURS=${MAX_HOURS:-20}
LOG=logs/overnight_supervisor.log
mkdir -p logs

counts() {
python - <<'EOF'
import json, glob, collections
c = collections.defaultdict(set)
for f in glob.glob("cache/generations*.jsonl"):
    for line in open(f, encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        c[r["generator"]].add((r["source_id"], r["level"]))
g, q, m = (len(c["gpt_oss_120b"]), len(c["qwen3_27b"]), len(c["gemma4_31b"]))
print(f"gpt_oss_120b={g}/888 qwen3_27b={q}/888 gemma4_31b={m}/180", "DONE" if g >= 888 and q >= 888 and m >= 180 else "")
EOF
}

for i in $(seq 1 "$MAX_HOURS"); do
  ts=$(date '+%Y%m%d_%H%M')
  echo "[$(date '+%Y-%m-%d %H:%M') PKT] pass $i start: $(counts)" >> "$LOG"
  if counts | grep -q DONE; then echo "[$(date '+%Y-%m-%d %H:%M') PKT] all targets complete, stopping" >> "$LOG"; break; fi
  python -u src/01_generate_variants.py --generators gpt_oss_120b qwen3_27b --cache generations.jsonl \
      > "logs/overnight_train_${ts}.log" 2>&1 &
  p1=$!
  python -u src/01_generate_variants.py --generators gemma4_31b --cache generations_heldout_gemma.jsonl \
      --patient-minutes 45 > "logs/overnight_gemma_${ts}.log" 2>&1 &
  p2=$!
  wait $p1 $p2
  echo "[$(date '+%Y-%m-%d %H:%M') PKT] pass $i end:   $(counts); stops: $(grep -h 'GENERATOR STOPPED' logs/overnight_*_${ts}.log | cut -c1-160 | tr '\n' '|')" >> "$LOG"
  if counts | grep -q DONE; then echo "[$(date '+%Y-%m-%d %H:%M') PKT] all targets complete, stopping" >> "$LOG"; break; fi
  sleep 3600
done
