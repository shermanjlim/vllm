#!/bin/bash

MODEL="meta-llama/Llama-3.1-8B-Instruct"
RESULTS_DIR="./results_dir"
NUM_PROMPTS=500
SERVER_LOG="./server.log"

# Define paths to your downloaded datasets
SHAREGPT_PATH="./ShareGPT_V3_unfiltered_cleaned_split.json"
BURSTGPT_PATH="./burstgpt_dataset.csv"

mkdir -p "$RESULTS_DIR"

start_server() {
  echo "Starting vLLM server..."
  vllm serve "$MODEL" \
    --gpu-memory-utilization 0.95 \
    --max-num-seqs 512 \
    --max-model-len 8192 \
    --enable-prefix-caching \
    --enable-chunked-prefill \
    > "$SERVER_LOG" 2>&1 &
  SERVER_PID=$!

  # Wait for server to be ready
  until curl -s http://localhost:8000/health > /dev/null 2>&1; do
    sleep 2
  done
  echo "Server ready (pid $SERVER_PID)"
}

stop_server() {
  echo "Stopping server..."
  kill $SERVER_PID 2>/dev/null
  wait $SERVER_PID 2>/dev/null
  sleep 5  # let GPU memory release
}

run_real_benchmark() {
  local name=$1
  local dataset=$2
  local dataset_path=$3
  local request_rate=$4

  start_server

  echo "Running benchmark: $name at request rate $request_rate"
  
  vllm bench serve \
    --model "$MODEL" \
    --dataset-name "$dataset" \
    --dataset-path "$dataset_path" \
    --num-prompts "$NUM_PROMPTS" \
    --request-rate "$request_rate" \
    --save-result --result-dir "$RESULTS_DIR" \
    --result-filename "${name}.json"

  stop_server
}

# ---------------------------------------------------------
# 1. Offline Processing (Maximum Throughput - inf request rate)
# ---------------------------------------------------------
run_real_benchmark "3b_sharegpt_offline" "sharegpt" "$SHAREGPT_PATH" "inf"
run_real_benchmark "3b_burstgpt_offline" "burstgpt" "$BURSTGPT_PATH" "inf"
