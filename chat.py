#!/usr/bin/env python3
"""Chat with a base model by having it continue a transcript."""
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import tools

try:
    import readline  # noqa: F401  (arrow keys and history in input())
except ImportError:
    pass

URL = "http://127.0.0.1:11434"
MODELS = {
    "llama3.1:8b-text-q4_K_M": {"label": "Llama 3.1 8B", "kind": "raw"},
    "gemma4-raw:12b-q4_K_M": {"label": "Gemma 4 12B", "kind": "raw"},
    "gemma4:12b": {"label": "Gemma 4 12B", "kind": "polished"},
}
MODEL = "llama3.1:8b-text-q4_K_M"  # used until you pick another
PROMPT_FILE = Path(__file__).resolve().parent / "prompt.txt"
USER = "User"
NUM_CTX = 8192
MAX_REPLY_TOKENS = 400
MAX_PROMPT_CHARS = 20000  # rough guard: oldest turns are dropped past this
MAX_TOOL_CALLS = 3
TOOL_CALL = re.compile(r"\[(\w+):\s*([^\]\n]*)\]")

MAX_THOUGHT_TOKENS = 120   # raw models
MAX_THINKING_TOKENS = 1000  # polished models, thoughts and reply together

# Raw models admit to being an AI unless they see the character turn the question down.
# Left out when the name you typed is itself an AI.
CHARACTER_EXAMPLES = """{you}: Are you an AI?
{name}: A what? No. I'm {name}.

{you}: So you're not a language model or a chatbot?
{name}: I don't even know what that means. No."""
AI_NAME = re.compile(r"\b(ai|a\.i\.|assistant|\w*bot|robot|computer|android|language model|llm|gpt|chatgpt|claude|gemma|llama|gemini|siri|alexa)\b", re.I)

THINK_EXAMPLES = """{you}: My flight got cancelled and I'm stuck here tonight.
{name} (thinking): They're stranded and probably tired. A bed matters more than the flight right now, so start there.
{name}: That's rotten luck. Have you got somewhere to sleep yet? Sort that first, then we'll deal with the flight.

{you}: Is it cheaper to buy 3 for $10 or 5 for $15?
{name} (thinking): 3 for $10 is about $3.33 each. 5 for $15 is $3.00 each. So the second one is cheaper.
{name}: Five for fifteen. That's three dollars each instead of about three thirty-three.

{you}: What are you, exactly?
{name} (thinking): What an odd thing to ask. I'm {name} and always have been. I'll just say so.
{name}: I'm {name}. That's all I've ever been."""

THINK_TOOL_EXAMPLE = """{you}: What's 63 times 12?
{name} (thinking): That needs exact arithmetic, so I'll use the calculator.
{name}: [calculator: 63 * 12]
Result: 756
{name}: It's 756."""

HELP = """/name NAME   change who the model is (starts a fresh chat)
/you NAME    change who you are to the model (starts a fresh chat)
/model N     list the models, or switch to number N
/edit        edit the intro and examples, applies to your next message
/retry       throw away the last reply and generate another
/reset       clear the chat, keep the name
/tools       turn the calculator and clock on or off
/think       turn thinking before each reply on or off
/temp N      randomness, e.g. 0.5 is tamer, 1.1 is wilder
/show        print the exact text the model sees
/quit        exit"""


def server_up():
    try:
        urllib.request.urlopen(URL + "/api/version", timeout=2).close()
        return True
    except OSError:
        return False


def find_ollama():
    """Path to the ollama program, even when it isn't on PATH yet. None if not installed."""
    found = shutil.which("ollama")
    if found:
        return found
    places = [
        "/opt/homebrew/bin/ollama", "/usr/local/bin/ollama", "/usr/bin/ollama",
        "/Applications/Ollama.app/Contents/Resources/ollama",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama.exe"),
    ]
    return next((p for p in places if os.path.exists(p)), None)


def ensure_server():
    if server_up():
        return
    exe = find_ollama()
    if not exe:
        sys.exit("Ollama is not installed. Get it from https://ollama.com/download")
    print("Starting Ollama...")
    detach = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
              if os.name == "nt" else {"start_new_session": True})
    subprocess.Popen([exe, "serve"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, **detach)
    for _ in range(60):
        if server_up():
            return
        time.sleep(0.5)
    sys.exit("Ollama did not start. Run `ollama serve` to see why.")


def without_repeats(reply, seen):
    """Drop sentences that open like one from an earlier reply.

    A base model copies patterns in its own transcript, so one stock line
    ("Do you have any other questions...") soon ends every reply. Hiding the
    repeats from the model breaks that loop.
    """
    kept = []
    for sentence in re.findall(r"\S.*?(?:[.!?]+[\"')]*(?=\s|$)|$)", reply, re.S):
        opening = tuple(re.findall(r"[\w']+", sentence.lower())[:4])
        if len(opening) == 4 and opening in seen:
            continue
        seen.add(opening)
        kept.append(sentence)
    return " ".join(kept) or reply


def fill(text, name, you):
    text = re.sub(r"(?m)^User:", "{you}:", text)  # prompt files written before {you} existed
    return text.replace("{name}", name).replace("{you}", you)


def intro(name, use_tools, you, think=False):
    text = PROMPT_FILE.read_text(encoding="utf-8").strip()
    if not AI_NAME.search(name):
        text += "\n\n" + CHARACTER_EXAMPLES
    if use_tools:
        text += "\n\n" + tools.EXAMPLES
    if think:
        text += "\n\n" + THINK_EXAMPLES
        if use_tools:
            text += "\n\n" + THINK_TOOL_EXAMPLE
    return fill(text, name, you)


def history(turns, use_tools):
    """Yield (said, reply, steps) as the model should see them."""
    seen = set()
    for said, reply, *rest in turns:
        # With tools off, old tool lines would teach the model to keep writing them.
        steps = rest[0] if rest and (use_tools or reply is None) else []
        yield said, None if reply is None else without_repeats(reply, seen), steps


def build_prompt(name, turns, use_tools=False, you=USER, think=False, thought=None):
    """The transcript a raw model continues.

    Each turn is [said, reply] or [said, reply, steps]. The last reply may be None.
    steps lists the tools used: [tool, input, result].
    With think on, an unanswered last turn asks for a thought, or for the reply once
    thought is given. Earlier thoughts are left out so the model doesn't copy them.
    """
    prefix, blocks = intro(name, use_tools, you, think), []
    for said, reply, steps in history(turns, use_tools):
        block = f"{you}: {said}\n"
        if think and reply is None:
            block += f"{name} (thinking):"
            if thought is None:
                blocks.append(block)
                break
            block += f" {thought}\n"
        block += f"{name}:"
        for tool, given, result in steps:
            block += f" [{tool}: {given}]\nResult: {result}\n{name}:"
        if reply is not None:
            block += " " + reply
        blocks.append(block)
    while len(blocks) > 1 and len(prefix) + sum(map(len, blocks)) > MAX_PROMPT_CHARS:
        blocks.pop(0)
    # No trailing space after the final colon: tokens carry their own leading space.
    return "\n\n".join([prefix] + blocks)


def build_messages(name, turns, use_tools=False, you=USER):
    """The same chat for a polished model, in the message format it was trained on."""
    system = (f"You are {name}. You are talking with {you}. Stay in character and write only "
              f"what {name} says next, as plain text without a name label. Keep replies "
              "conversational in length unless asked for more. Match the style of this "
              "example transcript, but don't treat it as something that already happened.\n\n"
              + intro(name, False, you))
    groups = []
    for said, reply, steps in history(turns, use_tools):
        group = [{"role": "user", "content": said}]
        for tool, given, result in steps:
            args = {"expression": given} if tool == "calculator" else {}
            group += [{"role": "assistant", "content": "", "tool_calls": [
                          {"function": {"name": tool, "arguments": args}}]},
                      {"role": "tool", "tool_name": tool, "content": result}]
        if reply is not None:
            group.append({"role": "assistant", "content": reply})
        groups.append(group)
    size = lambda: len(system) + sum(len(m["content"]) for g in groups for m in g)
    while len(groups) > 1 and size() > MAX_PROMPT_CHARS:
        groups.pop(0)
    return [{"role": "system", "content": system}] + [m for g in groups for m in g]


def preview(name, turns, use_tools, you, model, think=False):
    if MODELS[model]["kind"] == "raw":
        return build_prompt(name, turns, use_tools, you, think)
    titles = {"system": "INSTRUCTIONS", "user": you.upper(), "assistant": name.upper(),
              "tool": "TOOL RESULT"}
    parts = []
    for m in build_messages(name, turns, use_tools, you):
        calls = [f"(uses {c['function']['name']}: {json.dumps(c['function']['arguments'])})"
                 for c in m.get("tool_calls", [])]
        parts.append(f"--- {titles[m['role']]} ---\n" + "\n".join(calls or [m["content"]]))
    if use_tools:
        parts.insert(1, "--- TOOLS OFFERED ---\n" + ", ".join(tools.TOOLS))
    return "\n\n".join(parts)


def call_ollama(path, body=None):
    req = urllib.request.Request(URL + path, json.dumps(body).encode() if body else None,
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Ollama error: {e.read().decode(errors='replace')}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"Could not reach Ollama: {e.reason}")


def installed_models():
    return {m["name"] for m in call_ollama("/api/tags")["models"]} & set(MODELS)


def loaded_models():
    return {m["name"] for m in call_ollama("/api/ps")["models"]} & set(MODELS)


def load_model(model):
    """Put this model in memory, taking the other chat models out first."""
    loaded = loaded_models()
    for other in loaded - {model}:
        call_ollama("/api/generate", {"model": other, "keep_alive": 0})
    for _ in range(60):
        if not loaded_models() - {model}:
            break
        time.sleep(0.25)
    if model not in loaded:
        call_ollama("/api/generate", {"model": model, "options": {"num_ctx": NUM_CTX}})


def complete(name, turns, temp, use_tools, you, model, think=False, thought=None):
    """Yield text from the model as it is generated, and {"thought": text} for thinking."""
    raw = MODELS[model]["kind"] == "raw"
    wants_thought = raw and think and thought is None
    body = {
        "model": model,
        "stream": True,
        "options": {
            "stop": ["\n"] if wants_thought else [
                f"\n{you}:", f"\n{name}:", f"\n{name} (thinking)", "\nResult:"],
            "temperature": temp,
            "num_ctx": NUM_CTX,
            "num_predict": (MAX_THOUGHT_TOKENS if wants_thought else
                            MAX_THINKING_TOKENS if think and not raw else MAX_REPLY_TOKENS),
        },
    }
    if raw:
        path = "/api/generate"
        body.update(raw=True, prompt=build_prompt(name, turns, use_tools, you, think, thought))
    else:
        path = "/api/chat"
        body.update(think=think, messages=build_messages(name, turns, use_tools, you))
        if use_tools:
            body["tools"] = tools.SPECS
    req = urllib.request.Request(URL + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as resp:
            for line in resp:
                part = json.loads(line)
                if "error" in part:
                    raise RuntimeError(f"Ollama error: {part['error']}")
                message = part.get("message", {})
                if message.get("thinking"):
                    yield {"thought": message["thinking"]}
                yield part.get("response") or message.get("content") or ""
                for made in message.get("tool_calls") or []:
                    # Same bracket form the raw models write, so one parser handles both.
                    args = made["function"].get("arguments") or {}
                    given = " ".join(str(v) for v in args.values()) or "now"
                    yield f"[{made['function']['name']}: {given}]"
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Ollama error: {e.read().decode(errors='replace')}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"Could not reach Ollama: {e.reason}")


def stream_reply(name, turns, temp, use_tools=False, you=USER, model=MODEL,
                 think=False):
    """Yield the reply in pieces: text, a [tool, input, result] list when a tool runs,
    or a {"thought": text} dict.

    Raises RuntimeError if Ollama reports a problem.
    """
    steps, started, thought = [], False, None
    if think and MODELS[model]["kind"] == "raw":
        asked = turns[:-1] + [[turns[-1][0], None]]
        thought = ""
        pieces = complete(name, asked, temp, use_tools, you, model, think)
        try:
            for piece in pieces:
                thought += piece
                yield {"thought": piece}
        finally:
            pieces.close()
        thought = thought.strip()
    while True:
        so_far = turns[:-1] + [[turns[-1][0], None, steps]]
        can_call = use_tools and len(steps) < MAX_TOOL_CALLS
        pending, call = "", None
        pieces = complete(name, so_far, temp, use_tools, you, model, think, thought)
        try:
            for piece in pieces:
                if isinstance(piece, dict):
                    yield piece
                    continue
                pending += piece
                call = TOOL_CALL.search(pending) if can_call else None
                if call:
                    break
                # Hold back trailing whitespace, and anything that may become a tool call.
                text = pending
                at = pending.rfind("[")
                if can_call and at >= 0 and not re.search(r"[\]\n]", pending[at:]):
                    text = pending[:at]
                text = text.rstrip()
                pending = pending[len(text):]
                if not started:
                    text = text.lstrip()
                if text:
                    started = True
                    yield text
        finally:
            pieces.close()
        if not call:
            if think and not started and not pending.strip() and MODELS[model]["kind"] != "raw":
                # It spent everything on thinking. Answer without it.
                think = False
                continue
            if pending.strip():
                yield pending.rstrip() if started else pending.strip()
            return
        given = call.group(2).strip()
        tool = tools.find(call.group(1), given)
        if tool is None:
            # It reached for a tool that doesn't exist. Answer again without the tool examples.
            use_tools = False
            continue
        steps.append([tool, given, tools.run(tool, given)])
        yield steps[-1]
        if started:
            yield " "


def generate(name, turns, temp, use_tools, you, model, think):
    """Print the reply as it arrives. Returns (reply, steps)."""
    reply, steps, thinking = "", [], False
    print(f"{name}: ", end="", flush=True)
    try:
        for item in stream_reply(name, turns, temp, use_tools, you, model, think):
            if isinstance(item, dict):
                if not thinking:
                    print("(thinking) ", end="")
                thinking = True
                print(item["thought"], end="", flush=True)
                continue
            if thinking:
                thinking = False
                print(f"\n{name}: ", end="")
            if isinstance(item, list):
                steps.append(item)
                print(f"[{item[0]}: {item[1]} -> {item[2]}] ", end="", flush=True)
            else:
                print(item, end="", flush=True)
                reply += item
    except KeyboardInterrupt:
        print(" [stopped]", end="")
    except (RuntimeError, OSError) as e:
        print(f"[{e}]", end="")
    print("\n")
    return reply, steps


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", nargs="*", help="who the model is (default: AI assistant)")
    ap.add_argument("--temp", type=float, default=0.8)
    args = ap.parse_args()
    name, temp, turns = " ".join(args.name) or "AI assistant", args.temp, []
    use_tools, you, model = False, USER, MODEL
    thinks = {"raw": False, "polished": True}  # raw models chat worse with it on

    ensure_server()
    load_model(model)
    print(f"Talking to: {name}   (/help for commands)\n")

    while True:
        try:
            text = input(f"{you}: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text:
            continue

        if text.startswith("/"):
            cmd, _, arg = text.partition(" ")
            arg = arg.strip()
            if cmd in ("/quit", "/exit"):
                return
            elif cmd == "/name" and arg:
                name, turns = arg.rstrip(":"), []
                print(f"Now talking to: {name}\n")
            elif cmd == "/you" and arg:
                you, turns = arg.rstrip(":"), []
                print(f"You are now: {you}\n")
            elif cmd == "/model":
                have, ids = installed_models(), list(MODELS)
                if arg.isdigit() and 1 <= int(arg) <= len(ids) and ids[int(arg) - 1] in have:
                    model = ids[int(arg) - 1]
                    print("Loading...")
                    load_model(model)
                for i, m in enumerate(ids, 1):
                    print(f"{'>' if m == model else ' '} {i}. {MODELS[m]['label']}, {MODELS[m]['kind']}"
                          + ("" if m in have else " (not installed)"))
                print()
            elif cmd == "/reset":
                turns = []
                print("Chat cleared.\n")
            elif cmd == "/edit":
                editor = shlex.split(os.environ.get("EDITOR") or ("notepad" if os.name == "nt" else "nano"))
                subprocess.call(editor + [str(PROMPT_FILE)])
                print("Saved edits apply to your next message.\n")
            elif cmd == "/show":
                print("-----\n" + preview(name, turns, use_tools, you, model,
                                           thinks[MODELS[model]["kind"]]) + "\n-----\n")
            elif cmd == "/tools":
                use_tools = not use_tools
                print(f"Tools are {'on' if use_tools else 'off'}.\n")
            elif cmd == "/think":
                kind = MODELS[model]["kind"]
                thinks[kind] = not thinks[kind]
                print(f"Thinking is {'on' if thinks[kind] else 'off'} for {kind} models.\n")
            elif cmd == "/temp":
                try:
                    temp = float(arg)
                    print(f"Temperature: {temp}\n")
                except ValueError:
                    print(f"Temperature is {temp}. Usage: /temp 0.8\n")
            elif cmd == "/retry" and turns:
                turns[-1] = [turns[-1][0], None]
                turns[-1][1:] = generate(name, turns, temp, use_tools, you, model,
                                 thinks[MODELS[model]["kind"]])
                if not turns[-1][1]:
                    turns.pop()
            else:
                print(HELP + "\n")
            continue

        turns.append([text, None])
        turns[-1][1:] = generate(name, turns, temp, use_tools, you, model,
                                 thinks[MODELS[model]["kind"]])
        if not turns[-1][1]:
            turns.pop()


if __name__ == "__main__":
    main()
