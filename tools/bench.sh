#!/bin/sh
# AORYU workspace benchmark helper.
# Uses the local AORYU CLI to show model/runtime status.
# For full checks use: python tools/check
cd "$(dirname "$0")/.." || exit 1
if [ -x target/debug/aoryu ]; then
  AORYU=target/debug/aoryu
elif [ -x target/release/aoryu ]; then
  AORYU=target/release/aoryu
else
  echo "AORYU binary not found. Build it first: cargo build -p aoryu-cli"
  exit 1
fi
echo "AORYU quick benchmark/status"
echo
"$AORYU" models status "$@"
RC=$?
echo
echo "Tip: run python tools/check for workspace validation."
exit $RC
