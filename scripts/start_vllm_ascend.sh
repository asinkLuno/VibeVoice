#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/data1/model-agent-data/VibeVoice-ASR}"
ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-5,6}"
TP_SIZE="${TP_SIZE:-2}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"
PYTHON="${PYTHON:-/usr/local/python3.12.13/bin/python}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-$SCRIPT_DIR/../vllm_plugin/chat_templates/vibevoice.jinja}"

export ASCEND_RT_VISIBLE_DEVICES
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export VIBEVOICE_FFMPEG_MAX_CONCURRENCY="${VIBEVOICE_FFMPEG_MAX_CONCURRENCY:-16}"

# imageio-ffmpeg is installed with uv because this host has no system ffmpeg.
FFMPEG_EXE="$($PYTHON -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
FFMPEG_BIN_DIR="${TMPDIR:-/tmp}/vibevoice-ffmpeg-bin"
mkdir -p "$FFMPEG_BIN_DIR"
ln -sf "$FFMPEG_EXE" "$FFMPEG_BIN_DIR/ffmpeg"
export PATH="$FFMPEG_BIN_DIR:$PATH"

exec /usr/local/python3.12.13/bin/vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --served-model-name vibevoice \
  --trust-remote-code \
  --dtype bfloat16 \
  --tensor-parallel-size "$TP_SIZE" \
  --distributed-executor-backend mp \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  --no-enable-prefix-caching \
  --enable-chunked-prefill \
  --chat-template "$CHAT_TEMPLATE" \
  --chat-template-content-format openai \
  --allowed-local-media-path /data1
