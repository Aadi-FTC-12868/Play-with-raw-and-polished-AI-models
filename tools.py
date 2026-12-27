"""Tools the model can use.

A base model only continues text, so it learns a tool from the example in EXAMPLES.
Polished models have their own tool format and get SPECS instead.
To add one: write a function that takes and returns text, list it in TOOLS, then add an
example and a spec.
"""
import ast
import operator
import re
from datetime import datetime

OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def calculator(text):
    def work(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            return OPS[type(node.op)](work(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            a, b = work(node.left), work(node.right)
            if isinstance(node.op, ast.Pow) and (abs(b) > 200 or abs(a) > 1e6):
                raise ValueError("number too big")
            return OPS[type(node.op)](a, b)
        raise ValueError("only plain arithmetic works")

    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    text = text.replace("^", "**").replace("×", "*").replace("÷", "/").replace("$", "")
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%\s*of\b", r"\1 / 100 *", text)
    value = work(ast.parse(text.strip(), mode="eval").body)
    return f"{value:,.10g}" if isinstance(value, float) else f"{value:,}"


def clock(_):
    now = datetime.now()  # strftime has no portable way to drop leading zeros
    return f"{now:%A, %B} {now.day}, {now.year}, {now.hour % 12 or 12}:{now:%M %p}"


TOOLS = {"calculator": calculator, "clock": clock}



def spec(name, about, field=None, field_about=""):
    fields = {field: {"type": "string", "description": field_about}} if field else {}
    return {"type": "function", "function": {"name": name, "description": about, "parameters": {
        "type": "object", "properties": fields, "required": list(fields)}}}


SPECS = [
    spec("calculator", "Do arithmetic exactly.", "expression", "Plain arithmetic, e.g. 18 * 24"),
    spec("clock", "Get the current date and time."),
]

# Names the model tends to make up for a real tool.
ALIASES = {"calc": "calculator", "math": "calculator", "calendar": "clock",
           "date": "clock", "time": "clock"}

# Plain answers are mixed in on purpose. With tool examples only, the model starts
# every reply with a bracket and makes up tools that don't exist.
EXAMPLES = """{you}: What's 18 times 24?
{name}: [calculator: 18 * 24]
Result: 432
{name}: That comes to 432.

{you}: Do you like mornings?
{name}: I do, as long as nobody rushes me.

{you}: What day is it today?
{name}: [clock: now]
Result: Tuesday, March 4, 2025, 9:15 AM
{name}: It's Tuesday, March 4.

{you}: Why is the sky blue?
{name}: Sunlight is a mix of colors, and air scatters the blue part the most. So blue light reaches you from every direction at once.

{you}: Can you give me some advice on sleeping better?
{name}: Go to bed at the same time every night, keep the room cool, and leave your phone somewhere else. It takes about a week to notice."""


def find(tool, text):
    """The real tool this call means, or None if it makes no sense."""
    tool = ALIASES.get(tool.lower(), tool.lower())
    if tool not in TOOLS or (tool == "calculator" and not re.search(r"\d", text)):
        return None
    return tool


def run(tool, text):
    try:
        return TOOLS[tool](text)
    except Exception as e:
        return f"error, {e}"
