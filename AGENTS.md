# For coding agents

Follow the Setup section of README.md. Notes that save time:

- `setup.py` downloads about 37 GB. Run it in the background or with a long timeout, and rerun it if it
  stops. It resumes.
- Raw Gemma must be the base model. Never swap in an instruction-tuned ("it") Gemma if a step fails.
- Setup passes when `setup.py --check` prints "Raw Gemma replied:".
- Python standard library only. Don't add dependencies.
- Port 8765 is the page and 11434 is Ollama. Both stay on this computer.
