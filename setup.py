#!/usr/bin/env python3
"""Download the three models Base Chat uses, then check that raw Gemma replies.

  python3 setup.py                 set up every model, then test raw Gemma
  python3 setup.py --only gemma    just raw Gemma (choices: gemma, llama, polished)
  python3 setup.py --check         just test raw Gemma through the chat page's server

Safe to run again: finished steps are skipped and a broken download resumes.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import chat

HERE = Path(__file__).resolve().parent
DOWNLOADS = HERE / "downloads"
RAW_GEMMA = "gemma4-raw:12b-q4_K_M"
LLAMA = "llama3.1:8b-text-q4_K_M"
POLISHED = "gemma4:12b"

# Raw Gemma isn't in Ollama's library. This is Google's base model as converted by the
# llama.cpp team, pinned to one exact version, then shrunk here to Q4_K_M.
SOURCE_URL = ("https://huggingface.co/ggml-org/gemma-4-12B-GGUF/resolve/"
              "15c5280e1271f1c33c6d9176bf9f6b49f6498f06/gemma-4-12B-BF16.gguf")
SOURCE_SIZE = 23832042208
SOURCE_SHA256 = "2ed7b871110c282a2f1914b7b795cd59dc25a2e429f6015803fa29f7831621d1"
SMALL_NAME = "gemma-4-12B-Q4_K_M.gguf"
SMALL_SIZE = 7381372704
SMALL_SHA256 = "8e437e98cb2e59c7afe7f3c007767f15f4582353a7d5e16f0daf00e69c7a3da3"
GB = 1e9


def say(text):
    print(text, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def need_space(path, size):
    free = shutil.disk_usage(path).free
    if free < size:
        sys.exit(f"Not enough disk space: {size / GB:.0f} GB needed, {free / GB:.0f} GB free.")


def download(url, dest, size, digest):
    if dest.exists() and dest.stat().st_size == size:
        say("Already downloaded. Checking it...")
        if sha256(dest) == digest:
            return
        dest.unlink()
    part = dest.with_name(dest.name + ".part")
    failures = 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            part.unlink()
            have = 0
        if have == size:
            break
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-",
                                                       "User-Agent": "base-chat-setup"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                if have and resp.status != 206:
                    have = 0  # the server ignored the resume point
                shown = 0
                with open(part, "ab" if have else "wb") as f:
                    while True:
                        block = resp.read(1 << 20)
                        if not block:
                            break
                        f.write(block)
                        have += len(block)
                        failures = 0
                        if time.time() - shown > 15:
                            shown = time.time()
                            say(f"  {have / GB:.1f} of {size / GB:.1f} GB")
        except OSError as e:
            failures += 1
            if failures > 8:
                sys.exit(f"Download failed: {e}\nRun this again to resume.")
            say(f"  Connection problem ({e}). Retrying...")
            time.sleep(min(60, 2 ** failures))
    say("Checking the download...")
    if sha256(part) != digest:
        part.unlink()
        sys.exit("The download was damaged and has been removed. Run this again.")
    part.replace(dest)


def find_quantizer(given):
    if given:
        return given
    name = "llama-quantize" + (".exe" if os.name == "nt" else "")
    exe = Path(chat.find_ollama()).resolve().parent
    for folder in (exe, exe / "lib" / "ollama", exe.parent / "lib" / "ollama",
                   Path("/Applications/Ollama.app/Contents/Resources"),
                   Path("/usr/local/lib/ollama"), Path("/usr/lib/ollama")):
        if (folder / name).exists():
            return str(folder / name)
    found = shutil.which("llama-quantize")
    if found:
        return found
    sys.exit("Couldn't find llama-quantize, which normally comes with Ollama. Update Ollama, or "
             "get llama.cpp from https://github.com/ggml-org/llama.cpp/releases and run:\n"
             "  setup.py --quantizer PATH_TO_LLAMA_QUANTIZE")


def ollama(*args):
    if subprocess.call([chat.find_ollama(), *args], cwd=str(DOWNLOADS)):
        sys.exit(f"This failed: ollama {' '.join(args)}")


def setup_gemma(quantizer, keep):
    quantizer = find_quantizer(quantizer)
    small, source = DOWNLOADS / SMALL_NAME, DOWNLOADS / "gemma-4-12B-BF16.gguf"
    if not small.exists():
        already = sum(p.stat().st_size for p in DOWNLOADS.glob(source.name + "*"))
        need_space(DOWNLOADS, SOURCE_SIZE - already + 2 * SMALL_SIZE + 2 * GB)
        say(f"Downloading the original raw Gemma ({SOURCE_SIZE / GB:.0f} GB)...")
        download(SOURCE_URL, source, SOURCE_SIZE, SOURCE_SHA256)
        say("Shrinking it to 7.4 GB. This takes a few minutes...")
        part = DOWNLOADS / (SMALL_NAME + ".part")
        if subprocess.call([quantizer, str(source), str(part), "Q4_K_M"]):
            sys.exit("Shrinking raw Gemma failed. The message above says why.")
        part.replace(small)
    if sha256(small) == SMALL_SHA256:
        say("Raw Gemma is byte for byte the original Base Chat file.")
    else:
        say("Raw Gemma was built from the same original and settings, but isn't byte-identical to "
            "the first Base Chat file. That can happen on a different processor or Ollama version.")
    (DOWNLOADS / "Modelfile").write_text(f"FROM ./{SMALL_NAME}\n", encoding="utf-8")
    ollama("create", RAW_GEMMA, "-f", "Modelfile")
    if not keep:
        for path in (source, small):
            if path.exists():
                path.unlink()


def check():
    """Ask raw Gemma something through web.py, the same way the page does."""
    import web
    say("Testing raw Gemma through the chat page's server. The first load can take a few minutes...")
    server = None
    if not web.already_running():
        server = subprocess.Popen([sys.executable, str(HERE / "web.py"), "--no-open"],
                                  stdout=subprocess.DEVNULL)
        for _ in range(40):
            if web.already_running():
                break
            time.sleep(0.25)
        else:
            server.terminate()
            sys.exit(f"The chat page didn't start. Is something else using port {web.PORT}?")
    try:
        body = {"name": "AI assistant", "you": "User", "model": RAW_GEMMA, "temp": 0.8,
                "turns": [["Hello! What's a good name for a cat?", None]]}
        reply = ""
        for _ in range(3):  # a raw model sometimes says nothing
            req = urllib.request.Request(web.ADDRESS + "/api/chat", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req) as resp:
                for line in resp:
                    item = json.loads(line)
                    if "error" in item:
                        sys.exit(f"Raw Gemma failed: {item['error']}")
                    reply += item.get("text", "")
            if reply.strip():
                break
        if not reply.strip():
            sys.exit("Raw Gemma loaded but gave no reply. Run setup.py --check again.")
        say(f"\nRaw Gemma replied: {reply.strip()}\n")
    except OSError as e:
        sys.exit(f"The test failed: {e}")
    finally:
        try:
            chat.call_ollama("/api/generate", {"model": RAW_GEMMA, "keep_alive": 0})
        except (RuntimeError, OSError):
            pass
        if server:
            server.terminate()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["gemma", "llama", "polished"])
    ap.add_argument("--check", action="store_true", help="only test raw Gemma")
    ap.add_argument("--keep-downloads", action="store_true",
                    help="keep the big files in downloads/ after raw Gemma is installed")
    ap.add_argument("--quantizer", help="path to llama-quantize, if it isn't found")
    args = ap.parse_args()
    if args.quantizer:
        args.quantizer = str(Path(args.quantizer).resolve())

    chat.ensure_server()
    if not args.check:
        DOWNLOADS.mkdir(exist_ok=True)
        try:
            for key, model in (("gemma", RAW_GEMMA), ("llama", LLAMA), ("polished", POLISHED)):
                if args.only not in (None, key):
                    continue
                if model in chat.installed_models():
                    say(f"{model} is already installed.")
                elif key == "gemma":
                    setup_gemma(args.quantizer, args.keep_downloads)
                else:
                    say(f"Downloading {model}...")
                    ollama("pull", model)
        except RuntimeError as e:
            sys.exit(str(e))
    if args.check or args.only in (None, "gemma"):
        check()
    say("Done. Start the page with: "
        + ("start.bat" if os.name == "nt" else "./start.sh"))


if __name__ == "__main__":
    main()
