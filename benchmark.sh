#!/bin/bash

MODEL="meta-llama/Llama-3.1-8B-Instruct"
RESULTS_DIR="./results_dir"
NUM_PROMPTS=500
SERVER_LOG="./server.log"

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

run_benchmark() {
  local name=$1
  local input_len=$2
  local output_len=$3
  local prefix_len=$4

  start_server

  # Real measurement
  vllm bench serve \
    --model "$MODEL" \
    --dataset-name random \
    --random-input-len "$input_len" --random-output-len "$output_len" \
    --random-prefix-len "$prefix_len" \
    --num-prompts "$NUM_PROMPTS" --request-rate inf \
    --save-result --result-dir "$RESULTS_DIR" \
    --result-filename "${name}.json"

  stop_server
}

# No prefix
run_benchmark "short-short_noprefix"  128 128 0
run_benchmark "short-long_noprefix"   128 512 0
run_benchmark "long-short_noprefix"   512 128 0
run_benchmark "long-long_noprefix"    512 512 0

# With prefix
run_benchmark "short-short_prefix"    128 128 64
run_benchmark "short-long_prefix"     128 512 64
run_benchmark "long-short_prefix"     512 128 256
run_benchmark "long-long_prefix"      512 512 256

echo "Sweep complete. Results in $RESULTS_DIR/"
