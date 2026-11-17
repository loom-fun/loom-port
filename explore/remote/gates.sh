# usage: gates.sh LEVEL   (runs detached; log at ~/loom-next-test/q3b/gates_run.log)
set -e
R=~/loom-next-test
LL=$(bash $R/skills/loom-benchmark/scripts/fetch_llamacpp.sh $R/llamacpp-rocm | tail -1)
echo "llama.cpp: $LL"
cd $R/q3b
G=$(readlink -f pkg/parameter/Qwen2.5-3B-Instruct-Q4_K_M.gguf)
LOOM_ROOT=$R LEVEL=${1:-dev} LLAMACPP_DIR=$LL setsid nohup bash $R/skills/loom-benchmark/scripts/gates.sh \
  $R/q3b/pkg http://127.0.0.1:8140 "$G" $R/q3b/bench > gates_run.log 2>&1 < /dev/null &
echo "gates pid $!"
