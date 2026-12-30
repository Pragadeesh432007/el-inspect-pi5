#!/usr/bin/env bash
# Long unattended run of EL Inspect v3 with a health log every 60 s.
#   bash overnight.sh          start (survives closing the ssh window)
#   bash overnight.sh stop     stop and print a summary
cd "$(dirname "$0")" || exit 1
PY=~/venv/bin/python
if [ "$1" = "stop" ]; then
  [ -f overnight.pid ] || { echo "not running"; exit 1; }
  P=$(cat overnight.pid)
  kill -0 "$P" 2>/dev/null && echo "app was still running: YES" || echo "app was still running: NO (see overnight_app.log)"
  kill $(cat overnight_mon.pid) "$P" 2>/dev/null
  rm -f overnight.pid overnight_mon.pid
  $PY - <<'PYEOF'
import csv
r = list(csv.DictReader(open("overnight_health.csv")))
f = lambda k: [float(x[k]) for x in r if x[k]]
print("minutes logged:", len(r), "|", r[0]["time"], "->", r[-1]["time"])
for k in ("temp_c", "app_rss_mb", "mem_available_mb", "swap_used_mb"):
    v = f(k); print(f"{k}: first {v[0]:.0f}, last {v[-1]:.0f}, min {min(v):.0f}, max {max(v):.0f}")
print("throttled values seen:", sorted({x["throttled"] for x in r}))
print("cells inspected:", int(f("cells")[-1] - f("cells")[0]))
PYEOF
  grep -c Traceback overnight_app.log | sed 's/^/errors in app log: /'
  exit 0
fi
[ -f overnight.pid ] && kill -0 "$(cat overnight.pid)" 2>/dev/null && { echo "already running"; exit 1; }
if systemctl is-active --quiet el-inspect; then echo "stop the old app first: sudo systemctl stop el-inspect"; exit 1; fi
if pgrep -f "^[^ ]*python[0-9.]* [^ ]*pvel_app[.]py" >/dev/null; then echo "EL Inspect is already running in another window: press Ctrl+C there first"; exit 1; fi
nohup setsid $PY pvel_app.py --demo --serve 8000 > overnight_app.log 2>&1 < /dev/null &
P=$!; echo $P > overnight.pid
nohup setsid bash -c '
echo "time,temp_c,throttled,app_rss_mb,mem_available_mb,swap_used_mb,cells" > overnight_health.csv
while kill -0 '"$P"' 2>/dev/null; do
  echo "$(date +%FT%T),$(vcgencmd measure_temp | tr -dc 0-9.),$(vcgencmd get_throttled | cut -d= -f2),$(awk "/VmRSS/{print int(\$2/1024)}" /proc/'"$P"'/status),$(free -m | awk "/Mem:/{print \$7}"),$(free -m | awk "/Swap:/{print \$3}"),$(wc -l < inspection_log.csv)" >> overnight_health.csv
  sleep 60
done' > /dev/null 2>&1 < /dev/null &
echo $! > overnight_mon.pid
sleep 8
kill -0 $P 2>/dev/null && echo "running, pid $P. You can close this window and switch off the laptop." || { echo "FAILED:"; tail -5 overnight_app.log; rm -f overnight.pid; }
tail -n 1 overnight_health.csv
