#!/usr/bin/env bash
# Linux x86-64. Run a command with separate generator and judge servers.
set -euo pipefail
cd "$(dirname "$0")/.."
root="${MODEL_DIR:-$PWD/.cache/servers}"
mkdir -p "$root"
fetch() {
  local url="$1" dest="$2" sha="$3"
  if [[ ! -s "$dest" ]]; then
    curl --fail --location --retry 3 "$url" -o "$dest.part"
    mv "$dest.part" "$dest"
  fi
  echo "$sha  $dest" | sha256sum --check --status
}
fetch https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf "$root/gen.gguf" 6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e
fetch https://huggingface.co/bartowski/Phi-3.5-mini-instruct-GGUF/resolve/6d70da17e749a471ccb62ade694486011a75cda3/Phi-3.5-mini-instruct-Q4_K_M.gguf "$root/judge.gguf" e4165e3a71af97f1b4820da61079826d8752a2088e313af0c7d346796c38eff5
if [[ ! -x "$root/bin/llama-server" ]]; then
  mkdir -p "$root/bin"
  curl --fail --location --retry 3 https://github.com/ggml-org/llama.cpp/releases/download/b12815/llama-b12815-bin-ubuntu-x64.tar.gz -o "$root/runtime.tgz"
  tar -xzf "$root/runtime.tgz" --strip-components=1 -C "$root/bin"
fi
export LD_LIBRARY_PATH="$root/bin:${LD_LIBRARY_PATH:-}"
unset OPENAI_API_KEY GEN_API_KEY JUDGE_API_KEY
export GEN_PROVIDER=openai GEN_MODEL=qwen2.5-1.5b GEN_BASE_URL=http://127.0.0.1:18876/v1
export JUDGE_PROVIDER=llama-phi JUDGE_MODEL=phi-3.5-mini JUDGE_BASE_URL=http://127.0.0.1:18877
export GEN_INPUT_USD_PER_M=0 GEN_OUTPUT_USD_PER_M=0 JUDGE_INPUT_USD_PER_M=0 JUDGE_OUTPUT_USD_PER_M=0
pids=()
cleanup() { for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done; }
trap cleanup EXIT
for role in GEN JUDGE; do
  model="${role}_MODEL"
  url="${role}_BASE_URL"
  address="${!url%/v1}"
  template=()
  if [[ "$role" == JUDGE ]]; then template=(--chat-template-file scripts/phi35.jinja); fi
  "$root/bin/llama-server" -m "$root/${role,,}.gguf" --host 127.0.0.1 --port "${address##*:}" --alias "${!model}" -c 8192 -np 4 -t 4 --jinja "${template[@]}" >"$root/$role.log" 2>&1 &
  pid=$!
  pids+=("$pid")
  for attempt in {1..120}; do
    if curl -fsS "$address/health" >/dev/null 2>&1; then break; fi
    if ! kill -0 "$pid" 2>/dev/null; then tail -30 "$root/$role.log"; exit 1; fi
    sleep 1
  done
  curl -fsS "$address/health" >/dev/null
done
"$@"
