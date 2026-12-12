#!/usr/bin/env bash
# Fetch the reference repositories used for validation, pinned to the commits pywecsim was
# validated against. Usage:  scripts/fetch_reference_data.sh [DEST]   (default: ../ref)
# Afterwards point the test-suite at them with:  export PYWECSIM_REF=<DEST>
set -euo pipefail
DEST="${1:-$(cd "$(dirname "$0")/../.." && pwd)/ref}"
mkdir -p "$DEST"
fetch () {  # name url commit
  if [ ! -d "$DEST/$1/.git" ]; then
    git -c advice.detachedHead=false clone --filter=blob:none "$2" "$DEST/$1"
  fi
  git -C "$DEST/$1" fetch --quiet origin "$3" || true
  git -c advice.detachedHead=false -C "$DEST/$1" checkout --quiet "$3"
  echo "  $1 @ ${3:0:10}"
}
echo "Fetching reference data into $DEST"
fetch WEC-Sim              https://github.com/WEC-Sim/WEC-Sim.git              6a3ed0e3b58db70f9ef0f0571c824f2f125f81c4
fetch WEC-Sim_Applications https://github.com/WEC-Sim/WEC-Sim_Applications.git d53d4d4c9eda2581f04204f5d394a6ef84bb099e
fetch MoorDyn              https://github.com/FloatingArrayDesign/MoorDyn.git  bfc8a9932f291a5744411855b11b51763f63808c
echo "Done. export PYWECSIM_REF=$DEST"
