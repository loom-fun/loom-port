set -e
cd ~/loom-next-test/q3b
rm -rf pkg && python3 -c 'import zipfile; zipfile.ZipFile("pkg.zip").extractall("pkg")'
mkdir -p pkg/parameter
~/loom-next-test/.tools/bin/python - <<'EOF'
from huggingface_hub import hf_hub_download
import os
p = hf_hub_download("bartowski/Qwen2.5-3B-Instruct-GGUF", "Qwen2.5-3B-Instruct-Q4_K_M.gguf",
                    revision="f302c64a2269a69fb27b2f9473b362f5bb8e78d8")
p = os.path.realpath(p)
print(p, os.path.getsize(p))
dst = "pkg/parameter/Qwen2.5-3B-Instruct-Q4_K_M.gguf"
if os.path.exists(dst): os.remove(dst)
os.symlink(p, dst)
EOF
ls -la pkg/parameter
