#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=./config.env
source "${SCRIPT_DIR}/config.env"

if [[ ! -f "${COMFYUI_DIR}/main.py" ]]; then
    echo "[错误] 未找到 ${COMFYUI_DIR}/main.py，请先执行: bash ${SCRIPT_DIR}/deploy.sh" >&2
    exit 1
fi

RESOLVED_MODEL_DIR="$(python3 "${SCRIPT_DIR}/check_env.py" --model-dir "${MODEL_STORE_DIR}" --print-model-dir)"
EXTRA_PATHS_FILE="${COMFYUI_DIR}/extra_model_paths.yaml"

# 检查不持久盘上是否已有权重（实例重启后临时盘会被清空）
if ! find "${RESOLVED_MODEL_DIR}" -maxdepth 2 -name "*.safetensors" -print -quit 2>/dev/null | grep -q .; then
    echo "[提示] 未在 ${RESOLVED_MODEL_DIR} 检测到 .safetensors 权重（可能是实例重启导致临时盘清空）。"
    echo "       如需重新拉取权重并启动，请直接运行: bash ${SCRIPT_DIR}/deploy.sh"
fi

echo "======================================================================"
echo " 启动 ComfyUI (MiniMax-H3 / MI300X)"
echo "======================================================================"
echo "ComfyUI 目录(持久盘) : ${COMFYUI_DIR}"
echo "权重目录(不持久盘)   : ${RESOLVED_MODEL_DIR}"
echo "路径配置文件         : ${EXTRA_PATHS_FILE}"
echo "监听地址             : http://${COMFYUI_HOST}:${COMFYUI_PORT}"
echo "启动参数             : ${COMFYUI_EXTRA_ARGS}"
echo "----------------------------------------------------------------------"
echo "【魔搭 DSW 浏览器访问方式（官方内置代理，无需第三方穿透）】"
echo "把你当前 JupyterLab 地址栏的 /lab/... 替换为 /proxy/${COMFYUI_PORT}/ ："
echo "  原地址示例: https://dsw-gateway-<地区>.data.aliyun.com/dsw-<实例ID>/lab/"
echo "  访问地址  : https://dsw-gateway-<地区>.data.aliyun.com/dsw-<实例ID>/proxy/${COMFYUI_PORT}/"
echo "  (注意：末尾斜杠 / 必须保留)"
echo "======================================================================"

cd "${COMFYUI_DIR}"
# shellcheck disable=SC2086
exec python3 main.py --listen "${COMFYUI_HOST}" --port "${COMFYUI_PORT}" ${COMFYUI_EXTRA_ARGS}
