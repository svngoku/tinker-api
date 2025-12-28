#!/bin/bash

# Tinker API Backend Test Script
# This script tests all endpoints of the tinker-api backend

set -e

BASE_URL="${BASE_URL:-http://127.0.0.1:8080}"
API_KEY="${API_KEY:-}"  # Set if API_KEY is enabled in .env

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Helper function for auth header
auth_header() {
    if [ -n "$API_KEY" ]; then
        echo "-H \"Authorization: Bearer $API_KEY\""
    fi
}

print_step() {
    echo -e "\n${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${YELLOW}Step $1: $2${NC}"
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_info() {
    echo -e "${BLUE}ℹ $1${NC}"
}

# ============================================================================
# Step 1: Health Check
# ============================================================================
print_step "1" "Health Check"

HEALTH=$(curl -s "$BASE_URL/health")
echo "Response: $HEALTH"

if echo "$HEALTH" | grep -q '"ok":true'; then
    print_success "Health check passed"
else
    print_error "Health check failed"
    exit 1
fi

# ============================================================================
# Step 2: List Available Models
# ============================================================================
print_step "2" "List Available Models"

if [ -n "$API_KEY" ]; then
    MODELS=$(curl -s -H "Authorization: Bearer $API_KEY" "$BASE_URL/v1/models")
else
    MODELS=$(curl -s "$BASE_URL/v1/models")
fi

echo "Response: $MODELS" | head -c 500
echo "..."

if echo "$MODELS" | grep -q '"models"'; then
    print_success "Models endpoint working"
    # Extract first model for later use
    FIRST_MODEL=$(echo "$MODELS" | python3 -c "import sys, json; m = json.load(sys.stdin)['models']; print(m[0] if m else '')" 2>/dev/null || echo "")
    if [ -n "$FIRST_MODEL" ]; then
        print_info "First available model: $FIRST_MODEL"
    fi
else
    print_error "Models endpoint failed"
    echo "$MODELS"
fi

# ============================================================================
# Step 3: Create Sample Dataset (JSONL format)
# ============================================================================
print_step "3" "Create Sample Dataset"

# Create a temporary JSONL dataset file
DATASET_FILE="/tmp/test_dataset_$$.jsonl"
cat > "$DATASET_FILE" << 'EOF'
{"input": "Hello, how are you?", "output": "I'm doing great, thank you for asking!"}
{"input": "What is machine learning?", "output": "Machine learning is a subset of AI that enables systems to learn from data."}
{"input": "Explain Python in one sentence.", "output": "Python is a versatile, high-level programming language known for its readability."}
{"input": "What is fine-tuning?", "output": "Fine-tuning is adapting a pre-trained model to a specific task using additional training."}
{"input": "Define API.", "output": "An API is an interface that allows different software applications to communicate."}
EOF

echo "Created dataset file: $DATASET_FILE"
echo "Content:"
cat "$DATASET_FILE"
print_success "Dataset file created"

# ============================================================================
# Step 4: Upload Dataset
# ============================================================================
print_step "4" "Upload Dataset"

if [ -n "$API_KEY" ]; then
    UPLOAD_RESPONSE=$(curl -s -X POST \
        -H "Authorization: Bearer $API_KEY" \
        -H "Content-Type: application/octet-stream" \
        --data-binary @"$DATASET_FILE" \
        "$BASE_URL/v1/datasets")
else
    UPLOAD_RESPONSE=$(curl -s -X POST \
        -H "Content-Type: application/octet-stream" \
        --data-binary @"$DATASET_FILE" \
        "$BASE_URL/v1/datasets")
fi

echo "Response: $UPLOAD_RESPONSE"

DATASET_ID=$(echo "$UPLOAD_RESPONSE" | python3 -c "import sys, json; print(json.load(sys.stdin).get('dataset_id', ''))" 2>/dev/null || echo "")

if [ -n "$DATASET_ID" ]; then
    print_success "Dataset uploaded successfully"
    print_info "Dataset ID: $DATASET_ID"
else
    print_error "Dataset upload failed"
    exit 1
fi

# ============================================================================
# Step 5: Create Training Job
# ============================================================================
print_step "5" "Create Training Job"

# Use a small model for faster testing
MODEL_TO_USE="${MODEL_OVERRIDE:-meta-llama/Llama-3.2-1B}"
print_info "Using model: $MODEL_TO_USE"

JOB_PAYLOAD=$(cat << EOF
{
    "base_model": "$MODEL_TO_USE",
    "dataset_id": "$DATASET_ID",
    "rank": 16,
    "learning_rate": 0.0001,
    "steps": 10,
    "batch_size": 2,
    "checkpoint_every": 5
}
EOF
)

echo "Request payload:"
echo "$JOB_PAYLOAD" | python3 -m json.tool 2>/dev/null || echo "$JOB_PAYLOAD"

if [ -n "$API_KEY" ]; then
    JOB_RESPONSE=$(curl -s -X POST \
        -H "Authorization: Bearer $API_KEY" \
        -H "Content-Type: application/json" \
        -d "$JOB_PAYLOAD" \
        "$BASE_URL/v1/jobs")
else
    JOB_RESPONSE=$(curl -s -X POST \
        -H "Content-Type: application/json" \
        -d "$JOB_PAYLOAD" \
        "$BASE_URL/v1/jobs")
fi

echo "Response: $JOB_RESPONSE"

JOB_ID=$(echo "$JOB_RESPONSE" | python3 -c "import sys, json; print(json.load(sys.stdin).get('job_id', ''))" 2>/dev/null || echo "")

if [ -n "$JOB_ID" ]; then
    print_success "Training job created successfully"
    print_info "Job ID: $JOB_ID"
else
    print_error "Job creation failed"
    # Continue anyway to test other endpoints
fi

# ============================================================================
# Step 6: Get Job Status
# ============================================================================
print_step "6" "Get Job Status"

if [ -n "$JOB_ID" ]; then
    if [ -n "$API_KEY" ]; then
        JOB_STATUS=$(curl -s -H "Authorization: Bearer $API_KEY" "$BASE_URL/v1/jobs/$JOB_ID")
    else
        JOB_STATUS=$(curl -s "$BASE_URL/v1/jobs/$JOB_ID")
    fi
    
    echo "Response:"
    echo "$JOB_STATUS" | python3 -m json.tool 2>/dev/null || echo "$JOB_STATUS"
    
    if echo "$JOB_STATUS" | grep -q '"job"'; then
        print_success "Job status retrieved successfully"
        
        STATUS=$(echo "$JOB_STATUS" | python3 -c "import sys, json; print(json.load(sys.stdin)['job']['status'])" 2>/dev/null || echo "unknown")
        print_info "Current status: $STATUS"
    else
        print_error "Failed to get job status"
    fi
else
    print_info "Skipping - no job ID available"
fi

# ============================================================================
# Step 7: Poll Job Status (optional - wait for completion)
# ============================================================================
print_step "7" "Poll Job Status (5 iterations)"

if [ -n "$JOB_ID" ]; then
    for i in {1..5}; do
        sleep 2
        
        if [ -n "$API_KEY" ]; then
            JOB_STATUS=$(curl -s -H "Authorization: Bearer $API_KEY" "$BASE_URL/v1/jobs/$JOB_ID")
        else
            JOB_STATUS=$(curl -s "$BASE_URL/v1/jobs/$JOB_ID")
        fi
        
        STATUS=$(echo "$JOB_STATUS" | python3 -c "import sys, json; print(json.load(sys.stdin)['job']['status'])" 2>/dev/null || echo "unknown")
        STEP=$(echo "$JOB_STATUS" | python3 -c "import sys, json; print(json.load(sys.stdin)['job']['step'])" 2>/dev/null || echo "0")
        LOSS=$(echo "$JOB_STATUS" | python3 -c "import sys, json; print(json.load(sys.stdin)['job'].get('loss', 'N/A'))" 2>/dev/null || echo "N/A")
        
        echo "Poll $i: status=$STATUS, step=$STEP, loss=$LOSS"
        
        if [ "$STATUS" = "succeeded" ] || [ "$STATUS" = "failed" ] || [ "$STATUS" = "cancelled" ]; then
            print_info "Job finished with status: $STATUS"
            break
        fi
    done
else
    print_info "Skipping - no job ID available"
fi

# ============================================================================
# Step 8: Wait for Job Completion (extended polling)
# ============================================================================
print_step "8" "Wait for Job Completion (up to 60 iterations / ~2 min)"

if [ -n "$JOB_ID" ]; then
    for i in {1..60}; do
        sleep 2
        
        if [ -n "$API_KEY" ]; then
            JOB_STATUS=$(curl -s -H "Authorization: Bearer $API_KEY" "$BASE_URL/v1/jobs/$JOB_ID")
        else
            JOB_STATUS=$(curl -s "$BASE_URL/v1/jobs/$JOB_ID")
        fi
        
        STATUS=$(echo "$JOB_STATUS" | python3 -c "import sys, json; print(json.load(sys.stdin)['job']['status'])" 2>/dev/null || echo "unknown")
        STEP=$(echo "$JOB_STATUS" | python3 -c "import sys, json; print(json.load(sys.stdin)['job']['step'])" 2>/dev/null || echo "0")
        LOSS=$(echo "$JOB_STATUS" | python3 -c "import sys, json; print(json.load(sys.stdin)['job'].get('loss', 'N/A'))" 2>/dev/null || echo "N/A")
        
        echo "Poll $i: status=$STATUS, step=$STEP, loss=$LOSS"
        
        if [ "$STATUS" = "succeeded" ]; then
            print_success "Job completed successfully!"
            
            # Get final job details
            FINAL_CHECKPOINT=$(echo "$JOB_STATUS" | python3 -c "import sys, json; print(json.load(sys.stdin)['job'].get('final_checkpoint_path', 'N/A'))" 2>/dev/null || echo "N/A")
            SAMPLER_PATH=$(echo "$JOB_STATUS" | python3 -c "import sys, json; print(json.load(sys.stdin)['job'].get('sampler_path', 'N/A'))" 2>/dev/null || echo "N/A")
            
            print_info "Final checkpoint: $FINAL_CHECKPOINT"
            print_info "Sampler path: $SAMPLER_PATH"
            break
        elif [ "$STATUS" = "failed" ]; then
            print_error "Job failed!"
            ERROR_MSG=$(echo "$JOB_STATUS" | python3 -c "import sys, json; print(json.load(sys.stdin)['job'].get('error', 'Unknown error'))" 2>/dev/null || echo "Unknown")
            print_error "Error: $ERROR_MSG"
            break
        elif [ "$STATUS" = "cancelled" ]; then
            print_info "Job was cancelled"
            break
        fi
    done
    
    if [ "$STATUS" != "succeeded" ] && [ "$STATUS" != "failed" ] && [ "$STATUS" != "cancelled" ]; then
        print_info "Job still running after timeout. Check manually with:"
        echo "  curl $BASE_URL/v1/jobs/$JOB_ID"
    fi
else
    print_info "Skipping - no job ID available"
fi

# ============================================================================
# Step 9: Test 404 Error Handling
# ============================================================================
print_step "9" "Test Error Handling (404 for non-existent job)"

FAKE_JOB_ID="00000000-0000-0000-0000-000000000000"

if [ -n "$API_KEY" ]; then
    ERROR_RESPONSE=$(curl -s -H "Authorization: Bearer $API_KEY" "$BASE_URL/v1/jobs/$FAKE_JOB_ID")
else
    ERROR_RESPONSE=$(curl -s "$BASE_URL/v1/jobs/$FAKE_JOB_ID")
fi

echo "Response: $ERROR_RESPONSE"

if echo "$ERROR_RESPONSE" | grep -q '"error"'; then
    print_success "Error handling working correctly"
else
    print_error "Error handling may not be working"
fi

# ============================================================================
# Step 10: OpenAPI Documentation
# ============================================================================
print_step "10" "Check OpenAPI Documentation"

OPENAPI=$(curl -s "$BASE_URL/openapi.json" | head -c 200)
echo "Response (truncated): $OPENAPI..."

if echo "$OPENAPI" | grep -q 'openapi\|paths'; then
    print_success "OpenAPI documentation available"
    print_info "Full docs available at: $BASE_URL/docs"
else
    print_info "OpenAPI may not be fully configured"
fi

# ============================================================================
# Cleanup
# ============================================================================
print_step "✓" "Cleanup"

rm -f "$DATASET_FILE"
print_success "Temporary files cleaned up"

# ============================================================================
# Summary
# ============================================================================
echo -e "\n${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}Test Summary${NC}"
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo "Base URL: $BASE_URL"
echo "Dataset ID: ${DATASET_ID:-N/A}"
echo "Job ID: ${JOB_ID:-N/A}"
echo "Model used: ${MODEL_TO_USE:-N/A}"
echo ""
echo -e "${GREEN}All basic tests completed!${NC}"
echo ""
if [ -n "$SAMPLER_PATH" ] && [ "$SAMPLER_PATH" != "N/A" ]; then
    echo ""
    echo "To test sampling with the trained model:"
    echo "  curl -X POST -H 'Content-Type: application/json' \\"
    echo "    -d '{\"model_path\": \"$SAMPLER_PATH\", \"prompt\": \"Hello\", \"max_tokens\": 50}' \\"
    echo "    $BASE_URL/v1/sampling"
else
    echo ""
    echo "Next steps:"
    echo "  1. Make sure the worker is running: uv run python -m app.worker.main"
    echo "  2. Re-run this script to see jobs progress"
    echo "  3. Once a job succeeds, test sampling endpoint with the model path"
fi
