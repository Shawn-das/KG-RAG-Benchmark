"""Start the LLM server with settings from common/config.yaml.

Run on Kaggle:  python common/llm_server.py
Or in Python:   from common.llm_server import start_llm_server
"""
import os
import shutil
import subprocess
import time
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config():
    with open(ROOT / "common" / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def log_dir(cfg):
    path = ROOT / cfg["paths"]["index_dir"] / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def installed_version():
    if shutil.which("ollama") is None:
        return ""
    result = subprocess.run(["ollama", "--version"], capture_output=True, text=True)
    return result.stdout + result.stderr


def install_ollama(version):
    """Install the requested Ollama version if it is not already installed."""
    if version in installed_version().split():
        print(f"Ollama {version} is already installed")
        return
    print(f"Installing Ollama {version} (this can take a few minutes)...")
    subprocess.run("apt-get update -qq && apt-get install -y -qq zstd pciutils",
                   shell=True, check=True)
    subprocess.run(
        "set -o pipefail; curl -fsSL https://ollama.com/install.sh | sh",
        shell=True, executable="/bin/bash", check=True,
        env={**os.environ, "OLLAMA_VERSION": version},
    )
    if version not in installed_version().split():
        raise RuntimeError(f"Expected Ollama {version}, got: {installed_version()}")


def server_version(host, port):
    """Return the running server's version, or None if nothing is listening."""
    try:
        r = requests.get(f"http://{host}:{port}/api/version", timeout=3)
        r.raise_for_status()
        return r.json()["version"]
    except requests.RequestException:
        return None


def check_gpu(index):
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
        capture_output=True, text=True,
    ) if shutil.which("nvidia-smi") else None
    found = result.stdout.split() if result and result.returncode == 0 else []
    if str(index) not in found:
        raise RuntimeError(
            f"GPU {index} not found (found: {found}). "
            "In Kaggle choose Accelerator -> GPU T4 x2."
        )


def start_ollama(cfg, section, extra_env=None):
    """Start one Ollama server in the background, unless it is already running."""
    s = cfg[section]
    wanted = cfg["versions"]["ollama"]
    running = server_version(s["host"], s["port"])
    if running is None:
        check_gpu(s["gpu"])
        env = os.environ.copy()
        env.update({
            "CUDA_VISIBLE_DEVICES": str(s["gpu"]),
            "OLLAMA_HOST": f"{s['host']}:{s['port']}",
            "OLLAMA_NUM_PARALLEL": str(s["parallel_requests"]),
            "OLLAMA_KEEP_ALIVE": "-1",
        })
        env.update(extra_env or {})
        log_path = log_dir(cfg) / f"ollama_{section}.log"
        with open(log_path, "w") as log:
            process = subprocess.Popen(
                ["ollama", "serve"], env=env, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
        deadline = time.time() + 60
        while running is None:
            if process.poll() is not None or time.time() > deadline:
                raise RuntimeError(f"{section} server did not start. See {log_path}")
            time.sleep(1)
            running = server_version(s["host"], s["port"])
        print(f"Started {section} server on port {s['port']} (GPU {s['gpu']})")
    else:
        print(f"A server is already running on port {s['port']}; reusing it. "
              "Restart the session if you changed server settings.")
    if running != wanted:
        raise RuntimeError(f"Server version is {running}, config expects {wanted}")


def ollama_command(cfg, section, *args):
    """Run an ollama command against one of the two servers."""
    s = cfg[section]
    env = {**os.environ, "OLLAMA_HOST": f"{s['host']}:{s['port']}"}
    subprocess.run(["ollama", *args], env=env, check=True)


def post(url, api_key, payload):
    r = requests.post(url, json=payload, timeout=600,
                      headers={"Authorization": f"Bearer {api_key}"})
    if not r.ok:
        raise RuntimeError(f"Request to {url} failed ({r.status_code}): {r.text}")
    return r.json()


def start_llm_server():
    cfg = load_config()
    llm = cfg["llm"]
    install_ollama(cfg["versions"]["ollama"])

    extra_env = {
        "OLLAMA_FLASH_ATTENTION": "1" if llm["flash_attention"] else "0",
        "OLLAMA_KV_CACHE_TYPE": llm["kv_cache_type"],
    }
    start_ollama(cfg, "llm", extra_env)

    print(f"Pulling {llm['base_model']}...")
    ollama_command(cfg, "llm", "pull", llm["base_model"])

    modelfile = log_dir(cfg) / "Modelfile"
    modelfile.write_text(
        f"FROM {llm['base_model']}\n"
        f"PARAMETER num_ctx {llm['context_size']}\n"
        f"PARAMETER temperature {llm['temperature']}\n"
        f"PARAMETER seed {cfg['project']['seed']}\n"
    )
    ollama_command(cfg, "llm", "create", llm["model"], "-f", str(modelfile))

    print("Testing the LLM (the first request loads the model)...")
    reply = post(f"{llm['base_url']}/chat/completions", llm["api_key"], {
        "model": llm["model"],
        "messages": [{"role": "user", "content": "Say hi"}],
        "temperature": llm["temperature"],
        "seed": cfg["project"]["seed"],
    })
    text = reply["choices"][0]["message"]["content"].strip()
    if not text:
        raise RuntimeError(f"The LLM returned an empty answer: {reply}")
    print(f"Reply: {text}")
    print(f"Usage: {reply.get('usage')}")

    print("Check that PROCESSOR is '100% GPU' and CONTEXT matches the config:")
    ollama_command(cfg, "llm", "ps")
    print(f"OK: LLM server ready at {llm['base_url']}")


if __name__ == "__main__":
    start_llm_server()