"""Start the embedding server with settings from common/config.yaml.

Run on Kaggle:  python common/embed_server.py
Or in Python:   from common.embed_server import start_embed_server
"""
import sys
from pathlib import Path

# Lets this file find llm_server.py however it is run or imported.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from llm_server import (install_ollama, load_config, ollama_command, post,
                        start_ollama)


def start_embed_server():
    cfg = load_config()
    emb = cfg["embedding"]
    install_ollama(cfg["versions"]["ollama"])
    start_ollama(cfg, "embedding")

    print(f"Pulling {emb['model']}...")
    ollama_command(cfg, "embedding", "pull", emb["model"])

    print("Testing the embedding model...")
    reply = post(f"{emb['base_url']}/embeddings", emb["api_key"], {
        "model": emb["model"],
        "input": "hello world",
    })
    size = len(reply["data"][0]["embedding"])
    if size != emb["dimension"]:
        raise RuntimeError(f"Dimension is {size}, config expects {emb['dimension']}")
    print(f"Dimension: {size}")
    print(f"Usage: {reply.get('usage')}")

    print("Check that PROCESSOR is '100% GPU':")
    ollama_command(cfg, "embedding", "ps")
    print(f"OK: embedding server ready at {emb['base_url']}")


if __name__ == "__main__":
    start_embed_server()