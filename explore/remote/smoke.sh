PORT=${1:-8140}
for q in "What is the capital of France? Answer in one sentence." "Write a Python function that returns the n-th Fibonacci number." "Count from 1 to 10, separated by commas."; do
  body=$(python3 -c 'import json,sys; print(json.dumps({"model":"qwen2.5-3b-instruct","messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":200,"temperature":0}))' "$q")
  curl -s http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d "$body" | python3 -c '
import json,sys; r=json.load(sys.stdin); print("---", r.get("usage")); print(r["choices"][0]["message"]["content"] if "choices" in r else r)'
done
