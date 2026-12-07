#!/usr/bin/env python3
"""Selective downloader for Comfy-Org/MiniMax-H3 (ModelScope & HuggingFace).

Downloads only the required safetensors for the selected profile into an
ephemeral MODEL_STORE_DIR ({diffusion_models,text_encoders,vae,loras}/) so
100GB+ weights stay off persistent storage and download caches stay local too.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import shutil
import sys
from pathlib import Path
from typing import Iterable

from check_env import resolve_model_store_dir

SUBDIRS = ("diffusion_models", "text_encoders", "vae", "loras")

# Profile rules: (target_subdir, include_patterns, exclude_patterns)
# Patterns match against the file basename (case-insensitive).
PROFILES: dict[str, list[tuple[str, list[str], list[str]]]] = {
    "bf16_fl2va": [
        ("diffusion_models", ["*fl2va*bf16*.safetensors"], ["*pruned*"]),
        ("text_encoders", ["*qwen3vl*bf16*.safetensors"], ["*int8*", "*fp8*", "*fp4*", "*awq*"]),
        ("vae", ["*video_vae*fp16*.safetensors", "*audio_vae*fp32*.safetensors"], []),
    ],
    "bf16_full": [
        ("diffusion_models", ["*fl2va*bf16*.safetensors", "*ref2va*bf16*.safetensors"], ["*pruned*"]),
        ("text_encoders", ["*qwen3vl*bf16*.safetensors"], ["*int8*", "*fp8*", "*fp4*", "*awq*"]),
        ("vae", ["*video_vae*fp16*.safetensors", "*audio_vae*fp32*.safetensors"], []),
    ],
    "pruned_bf16": [
        ("diffusion_models", ["*fl2va*pruned*bf16*.safetensors"], []),
        ("text_encoders", ["*qwen3vl*bf16*.safetensors"], ["*int8*", "*fp8*", "*fp4*", "*awq*"]),
        ("vae", ["*video_vae*fp16*.safetensors", "*audio_vae*fp32*.safetensors"], []),
    ],
}

TURBO_LORA_RULE: tuple[str, list[str], list[str]] = (
    "loras",
    ["*turbo*bf16*.safetensors"],
    ["*int8*", "*fp8*", "*fp4*"],
)

# Static fallback allow_patterns if remote file listing is unavailable.
FALLBACK_ALLOW_PATTERNS: dict[str, list[str]] = {
    "bf16_fl2va": [
        "*diffusion_models/*fl2va_bf16*.safetensors",
        "*text_encoders/*qwen3vl*bf16*.safetensors",
        "*vae/*video_vae_fp16*.safetensors",
        "*vae/*audio_vae_fp32*.safetensors",
    ],
    "bf16_full": [
        "*diffusion_models/*fl2va_bf16*.safetensors",
        "*diffusion_models/*ref2va_bf16*.safetensors",
        "*text_encoders/*qwen3vl*bf16*.safetensors",
        "*vae/*video_vae_fp16*.safetensors",
        "*vae/*audio_vae_fp32*.safetensors",
    ],
    "pruned_bf16": [
        "*diffusion_models/*fl2va_pruned_bf16*.safetensors",
        "*text_encoders/*qwen3vl*bf16*.safetensors",
        "*vae/*video_vae_fp16*.safetensors",
        "*vae/*audio_vae_fp32*.safetensors",
    ],
}


def infer_subdir(rel_path: str) -> str | None:
    parts = [p.lower() for p in Path(rel_path).parts]
    for sub in SUBDIRS:
        if sub in parts:
            return sub
    name = Path(rel_path).name.lower()
    if "vae" in name:
        return "vae"
    if "qwen" in name or "encoder" in name:
        return "text_encoders"
    if "lora" in name or "turbo" in name:
        return "loras"
    if "fl2va" in name or "ref2va" in name:
        return "diffusion_models"
    return None


def match_remote_files(
    remote_files: Iterable[tuple[str, int | None]],
    profile: str,
    include_turbo_lora: bool,
) -> list[tuple[str, str, int | None]]:
    """Return list of (remote_rel_path, target_subdir, size_bytes)."""
    rules = list(PROFILES[profile])
    if include_turbo_lora:
        rules.append(TURBO_LORA_RULE)

    selected: list[tuple[str, str, int | None]] = []
    seen: set[str] = set()

    for rel_path, size_bytes in remote_files:
        if not rel_path.lower().endswith(".safetensors"):
            continue
        subdir = infer_subdir(rel_path)
        if subdir is None:
            continue
        name_lower = Path(rel_path).name.lower()
        for rule_subdir, includes, excludes in rules:
            if rule_subdir != subdir:
                continue
            if any(fnmatch.fnmatch(name_lower, pat) for pat in includes) and not any(
                fnmatch.fnmatch(name_lower, pat) for pat in excludes
            ):
                if rel_path not in seen:
                    seen.add(rel_path)
                    selected.append((rel_path, subdir, size_bytes))
                break
    return sorted(selected, key=lambda x: (x[1], x[0]))


def list_modelscope_files(repo_id: str) -> list[tuple[str, int | None]]:
    from modelscope.hub.api import HubApi  # type: ignore

    api = HubApi()
    raw_files = api.get_model_files(model_id=repo_id, recursive=True)
    result: list[tuple[str, int | None]] = []
    for item in raw_files:
        if isinstance(item, dict):
            path = item.get("Path") or item.get("path") or item.get("Name")
            size = item.get("Size") or item.get("size")
            if path:
                result.append((str(path), int(size) if size is not None else None))
        elif isinstance(item, str):
            result.append((item, None))
    return result


def list_hf_files(repo_id: str) -> list[tuple[str, int | None]]:
    from huggingface_hub import HfApi  # type: ignore

    api = HfApi()
    info = api.model_info(repo_id, files_metadata=True)
    result: list[tuple[str, int | None]] = []
    for sibling in info.siblings or []:
        result.append((sibling.rfilename, getattr(sibling, "size", None)))
    return result


def organize_downloaded_files(staging_dir: Path, models_dir: Path) -> list[Path]:
    """Move safetensors from staging_dir into models_dir/<subdir>/<filename>."""
    placed: list[Path] = []
    for src in sorted(staging_dir.rglob("*.safetensors")):
        if not src.is_file():
            continue
        rel = str(src.relative_to(staging_dir))
        subdir = infer_subdir(rel)
        if subdir is None:
            continue
        dest_dir = models_dir / subdir
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / src.name
        if dest.resolve() == src.resolve():
            placed.append(dest)
            continue
        if dest.exists() and dest.stat().st_size == src.stat().st_size:
            print(f"  [跳过] 已存在同名同大小文件: {dest}")
            placed.append(dest)
            continue
        shutil.move(str(src), str(dest))
        print(f"  [就位] {dest} ({dest.stat().st_size / (1024**3):.2f} GB)")
        placed.append(dest)
    return placed


def download_from_modelscope(repo_id: str, patterns: list[str], staging_dir: Path) -> Path:
    from modelscope import snapshot_download  # type: ignore

    print(f"[ModelScope] 开始下载 {repo_id} -> {staging_dir}")
    print(f"  匹配规则: {patterns}")
    local_path = snapshot_download(
        model_id=repo_id,
        local_dir=str(staging_dir),
        allow_patterns=patterns,
    )
    return Path(local_path)


def download_from_hf(repo_id: str, patterns: list[str], staging_dir: Path) -> Path:
    from huggingface_hub import snapshot_download  # type: ignore

    print(f"[HuggingFace] 开始下载 {repo_id} -> {staging_dir}")
    print(f"  匹配规则: {patterns}")
    local_path = snapshot_download(
        repo_id=repo_id,
        local_dir=str(staging_dir),
        allow_patterns=patterns,
    )
    return Path(local_path)


def format_size(size_bytes: int | None) -> str:
    if size_bytes is None:
        return "未知大小"
    return f"{size_bytes / (1024**3):.2f} GB"


def main() -> int:
    parser = argparse.ArgumentParser(description="按需下载 Comfy-Org/MiniMax-H3 权重到不持久盘目录")
    parser.add_argument(
        "--model-dir",
        default=os.environ.get("MODEL_STORE_DIR", "auto"),
        help="模型权重存放目录（默认 auto 自动选空间最大的非持久盘）",
    )
    parser.add_argument(
        "--source",
        choices=("modelscope", "huggingface"),
        default=os.environ.get("DOWNLOAD_SOURCE", "modelscope"),
        help="下载源 (默认 modelscope)",
    )
    parser.add_argument(
        "--repo",
        default=os.environ.get("MODEL_REPO", "Comfy-Org/MiniMax-H3"),
        help="模型仓库 ID",
    )
    parser.add_argument(
        "--profile",
        choices=tuple(PROFILES.keys()),
        default=os.environ.get("MODEL_PROFILE", "bf16_fl2va"),
        help="模型档位",
    )
    parser.add_argument(
        "--no-turbo",
        action="store_true",
        default=os.environ.get("DOWNLOAD_TURBO_LORA", "true").lower() in ("0", "false", "no"),
        help="不下载 Turbo 加速 LoRA",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅预览匹配到的文件列表，不实际下载",
    )
    parser.add_argument(
        "--list-remote",
        action="store_true",
        help="列出远程仓库中所有 .safetensors 文件并退出",
    )
    args = parser.parse_args()

    models_dir = resolve_model_store_dir(args.model_dir)
    staging_dir = models_dir / ".staging"
    cache_dir = models_dir / ".cache"
    include_turbo = not args.no_turbo

    # Keep SDK caches on the ephemeral disk as well
    os.environ.setdefault("MODELSCOPE_CACHE", str(cache_dir / "modelscope"))
    os.environ.setdefault("HF_HOME", str(cache_dir / "huggingface"))

    print(f"配置: source={args.source} | repo={args.repo} | profile={args.profile} | turbo_lora={include_turbo}")
    print(f"目标权重目录（不持久盘）: {models_dir}")

    remote_files: list[tuple[str, int | None]] | None = None
    try:
        if args.source == "modelscope":
            remote_files = list_modelscope_files(args.repo)
        else:
            remote_files = list_hf_files(args.repo)
    except Exception as exc:
        print(f"[提示] 无法提前拉取远端文件清单 ({exc})，将改用通配符模式直接下载。")

    if args.list_remote:
        if not remote_files:
            print("[错误] 无法获取远端文件清单，请检查网络及 SDK 是否已安装。", file=sys.stderr)
            return 1
        print(f"\n远程仓库 {args.repo} 中的 .safetensors 文件：")
        for path, size in sorted(remote_files):
            if path.lower().endswith(".safetensors"):
                print(f"  - {path} ({format_size(size)})")
        return 0

    allow_patterns: list[str]
    if remote_files is not None:
        matched = match_remote_files(remote_files, args.profile, include_turbo)
        if not matched:
            print(
                "[警告] 未从远端文件清单精确匹配到任何文件，将回退到默认通配符规则。\n"
                "       可运行 `python3 download_models.py --list-remote` 查看最新文件名。"
            )
            allow_patterns = list(FALLBACK_ALLOW_PATTERNS[args.profile])
            if include_turbo:
                allow_patterns.append("*loras/*turbo*bf16*.safetensors")
        else:
            total_bytes = sum(s for _, _, s in matched if s is not None)
            print("\n计划下载以下权重文件:")
            for rel_path, subdir, size in matched:
                dest = models_dir / subdir / Path(rel_path).name
                status = "已存在" if dest.exists() else "待下载"
                print(f"  [{status}] {rel_path} -> {subdir}/ ({format_size(size)})")
            if total_bytes > 0:
                print(f"合计约: {total_bytes / (1024**3):.2f} GB\n")
            allow_patterns = [
                rel_path
                for rel_path, subdir, _ in matched
                if not (models_dir / subdir / Path(rel_path).name).exists()
            ]
            if not allow_patterns:
                print("所有目标权重文件均已存在，无需重复下载。")
                return 0
    else:
        allow_patterns = list(FALLBACK_ALLOW_PATTERNS[args.profile])
        if include_turbo:
            allow_patterns.append("*loras/*turbo*bf16*.safetensors")
        print(f"\n将按通配符规则下载: {allow_patterns}")

    if args.dry_run:
        print("[Dry-Run] 预览结束，未执行实际下载。")
        return 0

    staging_dir.mkdir(parents=True, exist_ok=True)
    if args.source == "modelscope":
        download_from_modelscope(args.repo, allow_patterns, staging_dir)
    else:
        download_from_hf(args.repo, allow_patterns, staging_dir)

    print(f"\n正在归位模型文件到 {models_dir}/ 对应子目录...")
    placed = organize_downloaded_files(staging_dir, models_dir)
    if not placed:
        print(
            "[警告] 未在下载目录中找到新的 .safetensors 文件，请运行\n"
            "       `python3 download_models.py --list-remote` 检查仓库文件名是否已更新。",
            file=sys.stderr,
        )
        return 1

    # Clean up staging & cache folders to maximize remaining ephemeral disk space
    shutil.rmtree(staging_dir, ignore_errors=True)
    shutil.rmtree(cache_dir, ignore_errors=True)

    print(f"\n模型下载与归位完成，共就位 {len(placed)} 个文件。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
