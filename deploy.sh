#!/usr/bin/env bash
set -euo pipefail

PROFILE="${DATABRICKS_CONFIG_PROFILE:-fevm-azure}"

APPS=(
  plain-python-agent-app
  langgraph-supervisor-agent-app
)

usage() {
  echo "Usage: $0 <app-name> [target]"
  echo ""
  echo "Available apps:"
  for app in "${APPS[@]}"; do echo "  $app"; done
  echo ""
  echo "Targets: dev (default), staging, prod"
  echo "Profile: $PROFILE (override with DATABRICKS_CONFIG_PROFILE)"
  exit 1
}

[[ $# -lt 1 ]] && usage

APP_DIR="$1"
TARGET="${2:-dev}"

if [[ ! -d "$APP_DIR" ]]; then
  echo "Error: Directory '$APP_DIR' not found."
  usage
fi

if [[ ! -f "$APP_DIR/databricks.yml" ]]; then
  echo "Error: No databricks.yml in '$APP_DIR'."
  exit 1
fi

echo "==> Deploying $APP_DIR (target: $TARGET, profile: $PROFILE)"
cd "$APP_DIR"

echo "==> Validating bundle..."
databricks bundle validate -t "$TARGET" --profile "$PROFILE"

echo "==> Deploying bundle..."
databricks bundle deploy -t "$TARGET" --profile "$PROFILE"

echo "==> Deploy complete!"
echo "    Run 'databricks apps list --profile $PROFILE' to check status."
