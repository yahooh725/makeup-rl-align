#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$ROOT/.venv"

mkdir -p "$ROOT/runs/logs" "$ROOT/vendor"

# Clone upstream FLUX-Makeup reference implementation (needed for BiSeNet mask_model)
if [ ! -d "$ROOT/vendor/FLUX-Makeup" ]; then
    git clone https://github.com/360CVGroup/FLUX-Makeup.git "$ROOT/vendor/FLUX-Makeup"
fi

if [ ! -d "$VENV" ]; then
    uv venv "$VENV" --python 3.12
fi

export UV_LINK_MODE=copy
export UV_HTTP_TIMEOUT=300
export UV_HTTP_RETRIES=6
export UV_CONCURRENT_DOWNLOADS=4

# Install PyTorch CUDA 12.8 matching RTX 3090 / 4090 drivers
uv pip install --python "$VENV/bin/python" \
    --index-url https://download.pytorch.org/whl/cu128 \
    torch torchvision torchaudio

# Install project dependencies
uv pip install --python "$VENV/bin/python" \
    -r "$ROOT/requirements.txt"

# Install facenet-pytorch without its legacy torch<2.3 pin (works cleanly on torch 2.x)
uv pip install --python "$VENV/bin/python" \
    --no-deps "facenet-pytorch>=2.6.0"

# Verify core imports, GPU visibility, and pre-cache auxiliary evaluation weights
"$VENV/bin/python" - <<'PY'
import torch, diffusers, transformers, peft, bitsandbytes, cv2, lpips, timm
from facenet_pytorch import InceptionResnetV1
import insightface

print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(), "gpus:", torch.cuda.device_count())
print("diffusers:", diffusers.__version__, "transformers:", transformers.__version__, "peft:", peft.__version__)
print("bitsandbytes:", bitsandbytes.__version__, "insightface:", insightface.__version__)
print("[Cache] Pre-caching LPIPS (alex), VGGFace2 (InceptionResnetV1), and InsightFace (buffalo_l)...", flush=True)
_ = lpips.LPIPS(net="alex")
_ = InceptionResnetV1(pretrained="vggface2").eval()
try:
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(320, 320))
    print("[Cache] InsightFace buffalo_l ready.", flush=True)
except Exception as e:
    print(f"[WARN] InsightFace buffalo_l cache failed ({e}); VGGFace2 fallback still available.", flush=True)
print("[DONE] Environment and auxiliary weights ready!", flush=True)
PY
