# usage: serve.sh PKG_MODEL_JSON PORT LOG
MODEL=$1; PORT=$2; LOG=$3
pgrep -af 'loom-serve|llama-server' || true
cd ~/loom-next-test
nohup .venv/bin/loom-serve --device='amdgpu://?completion_spin_ns=4294967295' --listen=127.0.0.1:$PORT \
  --model="$MODEL" --workers=8 --memory_bytes=17179869184 > "$LOG" 2>&1 &
echo "pid $!"
for i in $(seq 1 120); do
  sleep 3
  if ! kill -0 $! 2>/dev/null; then echo "DIED"; tail -40 "$LOG"; exit 1; fi
  s=$(curl -s http://127.0.0.1:$PORT/v1/status || true)
  if echo "$s" | grep -q '"ready"'; then echo "READY after $((i*3))s"; echo "$s" | head -c 1500; echo; exit 0; fi
done
echo TIMEOUT; tail -40 "$LOG"; curl -s http://127.0.0.1:$PORT/v1/status | head -c 1500
