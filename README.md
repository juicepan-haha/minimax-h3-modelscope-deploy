# MiniMax-H3 on ModelScope (MI300X) 一键部署项目

专为 **魔搭社区（ModelScope）MI300X（192GB HBM3 显存 / ROCm）** 容器实例打造的 ComfyUI + MiniMax-H3 一键部署项目，支持通过 **GitHub 克隆部署**，并实现 **持久盘与不持久盘分离存储**。

## 存储分离设计（核心）

```text
持久盘（如 /mnt/workspace）              不持久盘（默认自动选空间最大的非 tmpfs 目录，如 /root 或 /var/tmp）
├── minimax-h3-modelscope-deploy/       └── minimax_h3_models/
│   └── ComfyUI/                            ├── diffusion_models/  (~66GB BF16)
│       ├── extra_model_paths.yaml  ──────▶ ├── text_encoders/     (~64GB Qwen3-VL BF16)
│       ├── user/   (工作流持久化)          ├── vae/               (Video FP16 + Audio FP32)
│       ├── input/  (输入图持久化)          └── loras/             (Turbo LoRA)
│       └── output/ (成品视频持久化)            (下载缓存也在不持久盘，归位后自动清理)
```

- **不占持久盘配额**：135 GB+ 的大权重与下载缓存全部落在不持久盘，持久盘只放 ComfyUI、工作流和生成的成品视频。
- **ROCm 友好防踩坑**：安装 ComfyUI 依赖时自动锁定实例预装的 `torch / torchvision / torchaudio`，绝不覆盖 ROCm PyTorch。
- **MI300X 满血配置**：默认拉取原生 **BF16** 权重 + `--highvram` 常驻显存，无损画质且避开 NVIDIA 专属量化算子兼容问题。
- **重启秒恢复**：实例重启后临时盘权重被清空时，再次执行 `bash deploy.sh` 即可跳过重装、从魔搭高速拉回权重并直接启动。

---

## 目录结构

```text
minimax-h3-modelscope-deploy/
├── .gitignore          # 忽略 ComfyUI、权重与临时缓存，可直接推 GitHub
├── config.env          # 可调配置（权重盘、模型档位、端口等）
├── deploy.sh           # 一键部署主脚本（体检 -> ComfyUI -> 挂载路径 -> 下模型 -> 启动）
├── start.sh            # 权重仍在时的快速启动脚本
├── download_models.py  # 按需从魔搭精准下载权重到不持久盘
├── check_env.py        # GPU/ROCm/显存/内存/双盘空间体检 & 自动选盘工具
└── README.md
```

---

## 使用步骤

### 1. 在魔搭实例的持久盘克隆仓库并一键部署
打开魔搭 Notebook 的 **Terminal（终端）**，进入持久盘目录（通常为 `/mnt/workspace`）：

```bash
cd /mnt/workspace
git clone https://github.com/<你的用户名>/<你的仓库名>.git
cd <你的仓库名>
bash deploy.sh
```

> **提示**：脚本会自动探测可用空间最大的非持久盘（避开 `/mnt/workspace` 与 `tmpfs` 内存盘）作为 `MODEL_STORE_DIR`，并将路径写入 `ComfyUI/extra_model_paths.yaml`。

常用覆盖参数：
```bash
# 手动指定不持久盘权重路径（先 df -h 看空间最大的非持久目录）
MODEL_STORE_DIR=/root/minimax_h3_models bash deploy.sh

# 同时下载 FL2VA + REF2VA 双满血主模型（需确保临时盘可用空间 >= 220GB）
MODEL_PROFILE=bf16_full bash deploy.sh

# 临时盘空间紧张时，改用裁剪版 BF16（需约 110GB）
MODEL_PROFILE=pruned_bf16 bash deploy.sh

# 仅部署与下载，暂不启动 ComfyUI
bash deploy.sh --no-start

# 仅预览会匹配并下载哪些文件（不实际下载）
bash deploy.sh --dry-run
```

### 2. 通过魔搭官方 `/proxy/8188/` 打开 ComfyUI
启动后，把当前 JupyterLab 浏览器地址栏中的 `/lab/...` 替换为 `/proxy/8188/`（**保留末尾斜杠**）：

```text
原地址：https://dsw-gateway-<地区>.data.aliyun.com/dsw-<实例ID>/lab/
新地址：https://dsw-gateway-<地区>.data.aliyun.com/dsw-<实例ID>/proxy/8188/
```

### 3. 实例重启后的日常用法
- **未清空临时盘（仅需重启服务）**：`bash start.sh`
- **实例重启导致临时盘权重已清空**：直接再跑一遍 `bash deploy.sh`（持久盘的 ComfyUI、依赖、工作流与输出视频都在，只会高速重拉权重并启动）。

---

## 模型档位与临时盘空间参考

| `MODEL_PROFILE` | 下载内容 | 预计临时盘占用 | 适用场景 |
| :--- | :--- | :---: | :--- |
| `bf16_fl2va`（默认） | FL2VA BF16 + Qwen3-VL BF16 + 双VAE (+ Turbo LoRA) | ~135–145 GB | 文生视频 / 图生视频 / 首尾帧，MI300X 首选 |
| `bf16_full` | FL2VA + REF2VA 双 BF16 + Qwen3-VL BF16 + 双VAE | ~200–215 GB | 额外需要参考图/视频生视频（R2V） |
| `pruned_bf16` | FL2VA 裁剪版 BF16 + Qwen3-VL BF16 + 双VAE | ~105–115 GB | 不持久盘可用空间较紧张时 |
