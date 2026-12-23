#!/bin/zsh
# Nightly run started by launchd (deploy/launchd/). One instance at a time, kept awake
# with caffeinate, hard-killed if it overruns, logs rotated. Extra arguments are passed
# to `paper-triage nightly` (for example --force --max-minutes 30).
set -euo pipefail

ROOT="${0:A:h:h}"
cd "$ROOT"
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export PYTHONUNBUFFERED=1

LOG_DIR="$ROOT/logs/nightly"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/$(date +%Y%m%d-%H%M%S).log"
LOCK="$ROOT/logs/nightly.lock"
HARD_LIMIT_MIN="${PAPER_TRIAGE_HARD_LIMIT_MIN:-330}"   # Guard stops softly at 300 min

log() { print -r -- "$(date '+%F %T') nightly.sh: $*" >> "$LOG"; }

# Single instance: a lock directory with the owner's PID; a stale lock is replaced.
if ! mkdir "$LOCK" 2>/dev/null; then
  if [[ -f "$LOCK/pid" ]] && kill -0 "$(<"$LOCK/pid")" 2>/dev/null; then
    log "another run is active (pid $(<"$LOCK/pid")); exiting"
    exit 0
  fi
  rm -rf "$LOCK"; mkdir "$LOCK"
fi
print $$ > "$LOCK/pid"
trap 'rm -rf "$LOCK"' EXIT

log "start; args: $*"
log "power: $(pmset -g batt | head -1)"
log "sleep: $(pmset -g | grep -E 'SleepDisabled' || echo 'SleepDisabled n/a')"

# caffeinate: -i no idle sleep, -m no disk sleep, -s no system sleep on AC power.
# Closing the lid still sleeps the Mac unless Ajar (SleepDisabled=1) is on.
caffeinate -ims uv run --frozen --all-extras paper-triage nightly "$@" >> "$LOG" 2>&1 &
JOB=$!

# Watchdog: SIGTERM (the trainer checkpoints and exits), then SIGKILL after 5 minutes.
( sleep $(( HARD_LIMIT_MIN * 60 )); log "hard limit reached: SIGTERM"; pkill -TERM -P $JOB 2>/dev/null;
  kill -TERM $JOB 2>/dev/null; sleep 300; pkill -KILL -P $JOB 2>/dev/null; kill -KILL $JOB 2>/dev/null ) &
WATCHDOG=$!

set +e
wait $JOB
STATUS=$?
set -e
kill $WATCHDOG 2>/dev/null || true
log "finished with exit code $STATUS"

# Keep the 30 newest logs.
old=( "$LOG_DIR"/*.log(Nom[31,-1]) )
(( ${#old} )) && rm -f -- "${old[@]}"
exit $STATUS
