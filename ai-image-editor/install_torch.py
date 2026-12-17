"""Install a CUDA build of PyTorch that runs on RTX 50-series (Blackwell, sm_120) GPUs.

pip's default PyTorch on Windows is CPU-only, and Blackwell needs CUDA 12.8 or newer, so this
tries the official CUDA wheel indexes in order and keeps the first one that really runs on the GPU.
Run with --force to reinstall even when a working build is present.
"""

from __future__ import annotations

import subprocess
import sys

# Newest first. CUDA 13.x wheels need NVIDIA driver 580+; CUDA 12.8 wheels work from driver 570.
INDEXES = ["cu132", "cu130", "cu128"]

CHECK = (
    "import torch\n"
    "assert torch.cuda.is_available(), 'torch.cuda.is_available() is False (CPU-only build or driver problem)'\n"
    "x = torch.ones(1024, device='cuda') * 2\n"
    "assert x.sum().item() == 2048, 'GPU computation gave a wrong result'\n"
    "print(f'PyTorch {torch.__version__} (CUDA {torch.version.cuda}) on {torch.cuda.get_device_name(0)}')\n"
)


def check() -> tuple[bool, str]:
    r = subprocess.run([sys.executable, "-c", CHECK], capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    return r.returncode == 0, out.splitlines()[-1] if out else ""


def pip(*args: str) -> int:
    return subprocess.call([sys.executable, "-m", "pip", *args])


def main() -> int:
    ok, msg = check()
    if ok and "--force" not in sys.argv:
        print(f"OK: {msg}")
        return 0
    if msg:
        print(f"PyTorch needs (re)installing: {msg}")

    for index in INDEXES:
        print(f"\nInstalling PyTorch from the {index} index (about 3 GB)…")
        pip("uninstall", "-y", "torch", "torchvision")
        if pip("install", "torch", "torchvision", "--index-url", f"https://download.pytorch.org/whl/{index}") != 0:
            print(f"pip could not install the {index} build.")
            continue
        ok, msg = check()
        if ok:
            print(f"OK: {msg}")
            return 0
        print(f"The {index} build installed but does not run on this GPU: {msg}")

    print(
        "\nCould not get a working CUDA build of PyTorch.\n"
        "Update your NVIDIA driver (https://www.nvidia.com/drivers; RTX 50 series needs 570 or newer),\n"
        "reboot, and run setup again."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
