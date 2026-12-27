# Base Chat

A chat page for talking with raw language models on your own computer. A raw (base) model only
continues text. It was never trained to be an assistant, so Base Chat shows it a transcript and
lets it write the next line. Pick who the model is playing, pick who you are, and talk.

| Button on the page | Kind | Ollama name |
|---|---|---|
| Llama 3.1 8B | raw | `llama3.1:8b-text-q4_K_M` |
| Gemma 4 12B | raw | `gemma4-raw:12b-q4_K_M` |
| Gemma 4 12B | polished | `gemma4:12b` |

Everything runs locally. The page is only reachable from your own computer, and chats are saved
only in your browser.

## What you need

- A Mac, Windows or Linux computer. 32 GB of memory is comfortable. 16 GB works if little else is open.
- About 45 GB of free disk space during setup. It settles at about 20 GB.
- Python 3.9 or newer. No packages to install.
- [Ollama](https://ollama.com/download) 0.40.25 or newer.

A graphics card isn't required, but without one (or an Apple chip) replies are slow.

## Setup

1. Install Ollama and Python if they're missing.

   | | Ollama | Python |
   |---|---|---|
   | Mac | `brew install ollama`, or the app from ollama.com/download | `xcode-select --install` |
   | Windows | `winget install -e --id Ollama.Ollama` | `winget install -e --id Python.Python.3.13` |
   | Linux | `curl -fsSL https://ollama.com/install.sh \| sh` | your package manager |

   On Windows, open a new terminal afterwards so it finds them.

2. In this folder, run setup:

   - Mac or Linux: `python3 setup.py`
   - Windows: `py -3 setup.py`

   It downloads about 37 GB, installs all three models, then asks raw Gemma a question and prints
   its reply. If it's interrupted, run it again and it picks up where it stopped.

3. Start the page. It opens at http://localhost:8765.

   - Mac: double-click `Base Chat.app`, or run `./start.sh`
   - Windows: double-click `start.bat`
   - Linux: `./start.sh`

4. Click the **Gemma 4 12B, raw** button, wait for it to load, and say something.

Only one of the three models is kept in memory at a time. Ollama unloads an idle one after about
five minutes.

## Where raw Gemma comes from

Ollama's library doesn't have it. `setup.py` downloads Google's base model as converted by the
llama.cpp team ([ggml-org/gemma-4-12B-GGUF](https://huggingface.co/ggml-org/gemma-4-12B-GGUF),
pinned to one exact version and checked), then shrinks it from 24 GB to 7.4 GB with the
`llama-quantize` tool that comes with Ollama. The big download is deleted afterwards.

## Using it

- **Edit intro and examples** changes the transcript the model continues, stored in `prompt.txt`.
- **What the model sees** shows the exact text sent to the model.
- **Think first** and **Calculator and clock** are optional extras.
- If a raw model rambles or says nothing, press **Retry reply**. That's normal for raw models.
- There's also a terminal version: `python3 chat.py`, then `/help`.

## If something goes wrong

- *Test raw Gemma alone:* `python3 setup.py --check`
- *Set up one model only:* `python3 setup.py --only gemma` (or `llama`, `polished`)
- *A model button says "not installed":* run setup again.
- *Very slow or out of memory:* close other big apps and use one model at a time.

## Files

`page.html` is the page, `web.py` serves it, `chat.py` talks to Ollama and is the terminal version,
`tools.py` has the calculator and clock, `prompt.txt` is the intro, and `setup.py` installs the models.

The models have their own licenses: Apache 2.0 for Gemma 4, and the Llama 3.1 Community License.
