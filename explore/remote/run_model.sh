# usage: run_model.sh DIR REPO GGUF_FILE PORT LEVEL
# DIR (under ~/loom-next-test) holds pkg.zip + kit/: unpack, fetch weights, serve, smoke test, gates, stop.
set -u
R=~/loom-next-test; D=$R/$1; REPO=$2; FILE=$3; PORT=$4; LEVEL=$5
cd $D && rm -rf pkg bench && python3 -c 'import zipfile; zipfile.ZipFile("pkg.zip").extractall("pkg")' && mkdir -p pkg/parameter
find kit -name '*.sh' -exec sed -i 's/\r$//' {} +
$R/.tools/bin/python - "$REPO" "$FILE" <<'EOF' 2>/dev/null
import os, sys
from huggingface_hub import hf_hub_download
p = os.path.realpath(hf_hub_download(sys.argv[1], sys.argv[2]))
print("weights", p, os.path.getsize(p))
os.symlink(p, "pkg/parameter/" + sys.argv[2])
EOF
MODEL_ID=$(python3 -c 'import json; print(json.load(open("pkg/llm_config.json"))["model_id"])')
cd $R && setsid nohup .venv/bin/loom-serve --device='amdgpu://?completion_spin_ns=4294967295' --listen=127.0.0.1:$PORT \
  --model=$D/pkg/model.json --workers=8 --memory_bytes=17179869184 > $D/serve.log 2>&1 < /dev/null &
SP=$!
for i in $(seq 1 200); do
  sleep 3
  kill -0 $SP 2>/dev/null || { echo "loom-serve DIED"; tail -30 $D/serve.log; exit 1; }
  s=$(curl -s http://127.0.0.1:$PORT/v1/status || true)
  echo "$s" | grep -q '"registration":"failed"' && { echo "REGISTRATION FAILED"; echo "$s" | head -c 3000; kill $SP; exit 1; }
  echo "$s" | grep -q '"registration":"ready"' && { echo "READY after $((i*3))s"; echo "$s" | grep -o '"compilation":{[^}]*' | head -c 400; echo; break; }
done
for q in "What is the capital of France? Answer in one sentence." "Count from 1 to 10, separated by commas."; do
  body=$(python3 -c 'import json,sys; print(json.dumps({"model":sys.argv[2],"messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":100,"temperature":0}))' "$q" "$MODEL_ID")
  curl -s http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d "$body" | python3 -c '
import json,sys; r=json.load(sys.stdin); print("smoke:", r["choices"][0]["message"]["content"] if "choices" in r else r)'
done
G=$(readlink -f $D/pkg/parameter/$FILE)
LOOM_ROOT=$R LEVEL=$LEVEL LLAMACPP_DIR=$R/llamacpp-rocm/b1378 timeout 1800 bash $R/skills/loom-benchmark/scripts/gates.sh \
  $D/pkg http://127.0.0.1:$PORT "$G" $D/bench > $D/gates.log 2>&1
grep -E '^(== |GATES|   [0-9])' $D/gates.log
grep -h '"verdict"' $D/bench/gates_compare.log 2>/dev/null
grep -E '^ +[0-9]{4,} ' $D/bench/gates_compare.log 2>/dev/null
tail -1 $D/bench/gates_agent.log 2>/dev/null
P=$(ss -ltnpH "sport = :$PORT" | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2); [ -n "$P" ] && kill $P
echo done
