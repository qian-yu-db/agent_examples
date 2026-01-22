#!/bin/bash
set -e

# Databricks Asset Bundle deployment and run script
# Usage: ./run_workflow.sh [options]

PROFILE=""
TARGET="dev"
SKIP_VALIDATION=false
SKIP_DEPLOYMENT=false
JOB_ID=""
VARS=()

print_help() {
    echo "Usage: ./run_workflow.sh [options]"
    echo ""
    echo "Options:"
    echo "  --profile <name>      Databricks CLI profile to use"
    echo "  --target <target>     Deployment target (dev/prod). Default: dev"
    echo "  --skip-validation     Skip bundle validation step"
    echo "  --skip-deployment     Skip deployment, only run existing job"
    echo "  --job-id <id>         Run existing job by ID (requires --skip-deployment)"
    echo "  --var <key=value>     Override variable (can be used multiple times)"
    echo "  -h, --help            Show this help message"
    echo ""
    echo "Examples:"
    echo "  ./run_workflow.sh --target dev"
    echo "  ./run_workflow.sh --target prod --var catalog=prod_catalog"
    echo "  ./run_workflow.sh --profile my-profile --target dev"
}

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --profile)
            PROFILE="$2"
            shift 2
            ;;
        --target)
            TARGET="$2"
            shift 2
            ;;
        --skip-validation)
            SKIP_VALIDATION=true
            shift
            ;;
        --skip-deployment)
            SKIP_DEPLOYMENT=true
            shift
            ;;
        --job-id)
            JOB_ID="$2"
            shift 2
            ;;
        --var)
            VARS+=("--var" "$2")
            shift 2
            ;;
        -h|--help)
            print_help
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            print_help
            exit 1
            ;;
    esac
done

# Build profile flag
PROFILE_FLAG=""
if [ -n "$PROFILE" ]; then
    PROFILE_FLAG="--profile $PROFILE"
fi

echo "=========================================="
echo "Unstructured Data Prep Pipeline"
echo "=========================================="
echo "Target: $TARGET"
echo "Profile: ${PROFILE:-default}"
echo ""

# Change to script directory
cd "$(dirname "$0")"

# Validate bundle
if [ "$SKIP_VALIDATION" = false ]; then
    echo "Validating bundle..."
    databricks bundle validate -t "$TARGET" $PROFILE_FLAG "${VARS[@]}"
    echo "Validation successful"
    echo ""
fi

# Deploy bundle
if [ "$SKIP_DEPLOYMENT" = false ]; then
    echo "Deploying bundle..."
    databricks bundle deploy -t "$TARGET" $PROFILE_FLAG "${VARS[@]}"
    echo "Deployment successful"
    echo ""
fi

# Run the job
echo "Starting job run..."
if [ -n "$JOB_ID" ]; then
    RUN_OUTPUT=$(databricks jobs run-now $PROFILE_FLAG --job-id "$JOB_ID" --output json)
else
    RUN_OUTPUT=$(databricks bundle run -t "$TARGET" $PROFILE_FLAG "${VARS[@]}" unstructured_data_prep_job --output json 2>&1 || true)
fi

# Extract run ID if available
RUN_ID=$(echo "$RUN_OUTPUT" | grep -o '"run_id":[0-9]*' | grep -o '[0-9]*' | head -1 || true)

if [ -n "$RUN_ID" ]; then
    echo "Job started with run ID: $RUN_ID"
    echo ""
    echo "Monitor the job run in your Databricks workspace"
else
    echo "Job submitted. Check your Databricks workspace for status."
    echo "$RUN_OUTPUT"
fi

echo ""
echo "=========================================="
echo "Done!"
echo "=========================================="
