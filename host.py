import subprocess
import json
import os
import logging

with open("config.json", "r") as f:
    config = json.load(f)

all_proc = []

for conf in config:
    model_path = conf["agent"]["model_name"]
    port = conf["agent"]["port"]
    device = conf["agent"]["device"]
    gpu_util = conf["agent"].get("gpu_util", 0.5)

    my_env = os.environ.copy()

    cuda_visible_devices = ",".join(map(str, device))
    my_env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices

    cmd = [
        "python", "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_path,
        "--port", str(port),
        "--host", "0.0.0.0",
        "--max-model-len", "8192",
        "--max-num-batched-tokens", "4096",
        "--tensor-parallel-size", str(len(device)),
        "--gpu-memory-utilization", str(gpu_util),
        "--no-enable-prefix-caching"
    ]

    proc = subprocess.Popen(cmd, env=my_env)
    all_proc.append(proc)

for proc in all_proc:
    proc.wait()
