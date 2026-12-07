#!/usr/bin/env python3
"""Pre-flight environment checker for MiniMax-H3 on ModelScope (MI300X / ROCm)."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def get_fstype(path: Path) -> str:
    mounts = Path("/proc/mounts")
    if not mounts.exists():
        return "unknown"
    resolved = str(path.resolve())
    best_mount = ""
    best_fstype = "unknown"
    for line in mounts.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        mnt, fstype = parts[1], parts[2]
        if resolved == mnt or resolved.startswith(mnt.rstrip("/") + "/") or mnt == "/":
            if len(mnt) > len(best_mount):
                best_mount = mnt
                best_fstype = fstype
    return best_fstype


def resolve_model_store_dir(raw_value: str) -> Path:
    if raw_value and raw_value.lower() != "auto":
        return Path(raw_value).expanduser().resolve()

    candidates = [Path("/root"), Path("/var/tmp"), Path("/tmp")]
    home = Path.home()
    if home not in candidates and not str(home).startswith("/mnt/workspace"):
        candidates.append(home)

    real_disk: list[tuple[int, Path]] = []
    tmpfs_disk: list[tuple[int, Path]] = []

    for base in candidates:
        if not base.exists() or not os.access(base, os.W_OK | os.X_OK):
            continue
        if str(base.resolve()).startswith("/mnt/workspace"):
            continue
        try:
            free_bytes = shutil.disk_usage(base).free
        except OSError:
            continue
        fstype = get_fstype(base)
        entry = (free_bytes, base / "minimax_h3_models")
        if fstype == "tmpfs":
            tmpfs_disk.append(entry)
        else:
            real_disk.append(entry)

    pool = real_disk if real_disk else tmpfs_disk
    if not pool:
        return Path("/tmp/minimax_h3_models")
    pool.sort(key=lambda x: x[0], reverse=True)
    return pool[0][1]


def get_ram_gb() -> tuple[float, float] | None:
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return None
    total_kb = avail_kb = 0
    for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("MemTotal:"):
            total_kb = int(line.split()[1])
        elif line.startswith("MemAvailable:"):
            avail_kb = int(line.split()[1])
    if total_kb == 0:
        return None
    return total_kb / (1024 * 1024), avail_kb / (1024 * 1024)


def get_disk_gb(target: Path) -> tuple[float, float, Path, str]:
    check_path = target
    while not check_path.exists() and check_path != check_path.parent:
        check_path = check_path.parent
    usage = shutil.disk_usage(check_path)
    gb = 1024**3
    return usage.total / gb, usage.free / gb, check_path, get_fstype(check_path)


def check_torch_gpu() -> dict[str, str]:
    info: dict[str, str] = {}
    try:
        import torch  # type: ignore

        info["torch"] = torch.__version__
        info["hip"] = str(getattr(torch.version, "hip", None))
        info["cuda"] = str(getattr(torch.version, "cuda", None))
        avail = torch.cuda.is_available()
        info["gpu_available"] = str(avail)
        if avail:
            count = torch.cuda.device_count()
            info["gpu_count"] = str(count)
            names = []
            for idx in range(count):
                props = torch.cuda.get_device_properties(idx)
                vram_gb = props.total_memory / (1024**3)
                names.append(f"[{idx}] {props.name} ({vram_gb:.1f} GB)")
            info["gpus"] = "; ".join(names)
    except Exception as exc:
        info["torch_error"] = str(exc)
    return info


def check_smi() -> str:
    for tool in ("rocm-smi", "amd-smi", "nvidia-smi"):
        if shutil.which(tool):
            try:
                res = subprocess.run(
                    [tool, "--showproductname"] if tool == "rocm-smi" else [tool, "-L"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                out = (res.stdout or res.stderr).strip()
                first_lines = " | ".join(line.strip() for line in out.splitlines()[:3] if line.strip())
                return f"{tool}: {first_lines or 'detected'}"
            except Exception as exc:
                return f"{tool}: detected (query error: {exc})"
    return "未检测到 rocm-smi / nvidia-smi"


def check_sdk(pkg: str) -> str:
    try:
        mod = __import__(pkg)
        return getattr(mod, "__version__", "installed")
    except Exception:
        return "not installed"


def list_existing_models(models_root: Path) -> list[str]:
    found: list[str] = []
    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        sub_dir = models_root / sub
        if not sub_dir.exists():
            continue
        for f in sorted(sub_dir.glob("*.safetensors")):
            size_gb = f.stat().st_size / (1024**3)
            found.append(f"  - {sub}/{f.name} ({size_gb:.2f} GB)")
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description="检查 ModelScope MI300X / ComfyUI 环境状态")
    parser.add_argument(
        "--comfyui-dir",
        default=os.environ.get("COMFYUI_DIR", str(Path.cwd() / "ComfyUI")),
        help="ComfyUI 代码与输出目录（建议在持久盘）",
    )
    parser.add_argument(
        "--model-dir",
        default=os.environ.get("MODEL_STORE_DIR", "auto"),
        help="模型权重存放目录（默认 auto 自动选不持久盘）",
    )
    parser.add_argument(
        "--print-model-dir",
        action="store_true",
        help="仅输出解析后的模型目录路径并退出（供 Shell 脚本调用）",
    )
    parser.add_argument(
        "--min-disk-gb",
        type=float,
        default=140.0,
        help="建议最低剩余模型盘空间 (GB)",
    )
    args = parser.parse_args()

    model_dir = resolve_model_store_dir(args.model_dir)
    if args.print_model_dir:
        print(model_dir)
        return 0

    comfyui_dir = Path(args.comfyui_dir).expanduser().resolve()

    print("=" * 70)
    print(" MiniMax-H3 on ModelScope 环境体检")
    print("=" * 70)
    print(f"OS / Python   : {platform.system()} {platform.release()} / Python {platform.python_version()}")
    print(f"GPU CLI 工具  : {check_smi()}")

    tinfo = check_torch_gpu()
    if "torch_error" in tinfo:
        print(f"PyTorch       : 未安装或导入失败 ({tinfo['torch_error']})")
    else:
        backend = "ROCm (HIP)" if tinfo["hip"] != "None" else f"CUDA ({tinfo['cuda']})"
        print(f"PyTorch       : {tinfo['torch']} | 后端: {backend}")
        print(f"GPU 可用状态  : {tinfo['gpu_available']}")
        if "gpus" in tinfo:
            print(f"检测到显卡    : {tinfo['gpus']}")

    ram = get_ram_gb()
    if ram:
        print(f"系统内存(RAM) : 总计 {ram[0]:.1f} GB | 可用 {ram[1]:.1f} GB")

    c_tot, c_free, c_chk, c_fs = get_disk_gb(comfyui_dir)
    print(f"ComfyUI 目录  : {comfyui_dir} ({'已存在' if comfyui_dir.exists() else '尚未创建'})")
    print(f"  所在磁盘    : {c_chk} ({c_fs}) -> 总计 {c_tot:.1f} GB | 剩余 {c_free:.1f} GB")

    m_tot, m_free, m_chk, m_fs = get_disk_gb(model_dir)
    print(f"权重目录(临时): {model_dir} ({'已存在' if model_dir.exists() else '将自动创建'})")
    print(f"  所在磁盘    : {m_chk} ({m_fs}) -> 总计 {m_tot:.1f} GB | 剩余 {m_free:.1f} GB")
    if m_fs == "tmpfs":
        print("[警告] 权重目录落在 tmpfs（内存盘）上，大权重会占用系统内存！建议手动指定非 tmpfs 路径。")
    if m_free < args.min_disk_gb:
        print(
            f"[警告] 模型盘剩余空间 ({m_free:.1f} GB) 低于推荐值 ({args.min_disk_gb:.0f} GB)。\n"
            "       请执行 `df -h` 确认空间最大的非持久目录，并通过 MODEL_STORE_DIR=/目标路径 指定，\n"
            "       或改用 MODEL_PROFILE=pruned_bf16。"
        )

    print(f"modelscope    : {check_sdk('modelscope')}")
    print(f"huggingface   : {check_sdk('huggingface_hub')}")

    existing = list_existing_models(model_dir)
    if existing:
        print("权重目录已就位文件:")
        print("\n".join(existing))
    else:
        print("权重目录已就位文件: (暂无)")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
