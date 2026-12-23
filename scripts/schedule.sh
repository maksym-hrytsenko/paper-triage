#!/bin/zsh
# Install (or with --remove, uninstall) the nightly LaunchAgent for the current user.
set -euo pipefail
ROOT="${0:A:h:h}"
LABEL="com.paper-triage.nightly"
TARGET="$HOME/Library/LaunchAgents/$LABEL.plist"
DOMAIN="gui/$(id -u)"

launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
if [[ "${1:-}" == "--remove" ]]; then
  rm -f "$TARGET"
  print "removed $LABEL"
  exit 0
fi
mkdir -p "$ROOT/logs" "$HOME/Library/LaunchAgents"
sed "s#__ROOT__#$ROOT#g" "$ROOT/deploy/launchd/$LABEL.plist.template" > "$TARGET"
plutil -lint "$TARGET"
launchctl bootstrap "$DOMAIN" "$TARGET"
launchctl print "$DOMAIN/$LABEL" | grep -E "state|path|next" || true
print "installed $LABEL: every night at 01:00 (logs in $ROOT/logs/nightly)"
