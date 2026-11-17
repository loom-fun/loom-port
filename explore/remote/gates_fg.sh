R=~/loom-next-test
cd $R/q3b; ls -la bench 2>&1 | head; cat gates_run.log
G=$(readlink -f pkg/parameter/Qwen2.5-3B-Instruct-Q4_K_M.gguf)
LOOM_ROOT=$R LEVEL=${2:-dev} LLAMACPP_DIR=$R/llamacpp-rocm/b1378 timeout ${1:-60} bash -x $R/skills/loom-benchmark/scripts/gates.sh \
  $R/q3b/pkg http://127.0.0.1:8140 "$G" $R/q3b/bench 2>&1 | tail -40
