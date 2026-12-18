import ast
import builtins
import collections
import functools
import itertools
import math
import os
import string
import sys
import types

import torch

ALLOWED_MODULES = {"math": math, "itertools": itertools, "collections": collections, "functools": functools}
TORCH_SUBMODULES = {"linalg": {}, "fft": {}, "special": {}, "nn": {"functional": {}, "init": {}}}
DENIED_ATTRIBUTES = {
    "gi_frame", "gi_code", "gi_yieldfrom", "cr_frame", "cr_code", "cr_await", "ag_frame", "ag_code", "ag_await",
    "f_globals", "f_locals", "f_builtins", "f_back", "f_code", "tb_frame", "tb_next", "co_code",
    "storage", "untyped_storage", "from_file", "tofile", "dump", "dumps", "ctypes", "save", "load",
    "share_memory_", "register_hook", "mro", "with_traceback", "format_map",
    "compile", "ops", "classes", "library", "hub", "set_num_threads", "set_num_interop_threads", "set_default_device",
}
SAFE_BUILTINS = (
    "abs", "all", "any", "bin", "bool", "callable", "chr", "dict", "dir", "divmod", "enumerate", "filter", "float",
    "format", "frozenset", "hasattr", "hash", "hex", "int", "isinstance", "issubclass", "iter", "len", "list", "map",
    "max", "min", "next", "oct", "ord", "pow", "range", "repr", "reversed", "round", "set", "slice", "sorted", "str",
    "sum", "tuple", "zip", "Exception", "ArithmeticError", "AssertionError", "AttributeError", "IndexError",
    "KeyError", "LookupError", "NameError", "NotImplementedError", "RuntimeError", "StopIteration", "TypeError",
    "ValueError", "ZeroDivisionError",
)
BLOCKED_EVENTS = (
    "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.startfile", "os.kill", "os.fork", "subprocess.",
    "ctypes.", "socket.", "urllib.", "http.", "ftplib.", "smtplib.", "webbrowser.", "winreg.", "msvcrt.",
    "os.remove", "os.unlink", "os.rename", "os.replace", "os.rmdir", "os.mkdir", "os.makedirs", "os.chmod",
    "os.chown", "os.link", "os.symlink", "os.truncate", "os.putenv", "os.unsetenv", "os.chdir", "shutil.",
)
PATH_EVENTS = ("open", "os.listdir", "os.scandir", "glob.glob", "os.walk")
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC


class ModuleView:
    def __init__(self, name: str, attributes: dict):
        self.__dict__.update(attributes)
        self.__name = name

    def __repr__(self) -> str:
        return f"<module '{self.__name}' (restricted)>"


def is_hidden(name: str) -> bool:
    return name.startswith("_") and name != "_"


def module_view(name: str, module, children: dict) -> ModuleView:
    attributes = {}
    for key in dir(module):
        if is_hidden(key) or key in DENIED_ATTRIBUTES:
            continue
        value = getattr(module, key, None)
        if isinstance(value, types.ModuleType):
            if key in children:
                attributes[key] = module_view(f"{name}.{key}", value, children[key])
            continue
        attributes[key] = value
    return ModuleView(name, attributes)


def import_for_cell(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and name in ALLOWED_MODULES:
        return ALLOWED_MODULES[name]
    return builtins.__import__(name, globals, locals, fromlist, level)


def restricted_namespace() -> dict:
    ALLOWED_MODULES["torch"] = module_view("torch", torch, TORCH_SUBMODULES)
    safe = {name: getattr(builtins, name) for name in SAFE_BUILTINS}
    safe["__import__"] = import_for_cell
    return {"__builtins__": safe, "torch": ALLOWED_MODULES["torch"], "math": math}


def check_code(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        problem = node_problem(node)
        if problem:
            raise PermissionError(f"line {getattr(node, 'lineno', '?')}: {problem} Only kernel functions and tensor code are allowed.")


def node_problem(node: ast.AST) -> str | None:
    for key in ("id", "attr", "name", "asname", "arg"):
        value = getattr(node, key, None)
        if isinstance(value, str) and is_hidden(value):
            return f"the name '{value}' is not allowed."
    if isinstance(node, ast.Match):
        return "'match' statements are not allowed."
    if isinstance(node, ast.Attribute) and node.attr in DENIED_ATTRIBUTES:
        return f"the attribute '.{node.attr}' is not allowed."
    if isinstance(node, ast.Attribute) and node.attr == "format":
        return format_problem(node.value)
    if isinstance(node, ast.Import):
        blocked = [alias.name for alias in node.names if alias.name not in ALLOWED_MODULES and alias.name != "torch"]
        return f"importing '{blocked[0]}' is not allowed." if blocked else None
    if isinstance(node, ast.ImportFrom):
        allowed = node.level == 0 and node.module in {*ALLOWED_MODULES, "torch"} and not any(is_hidden(alias.name) for alias in node.names)
        return None if allowed else f"importing from '{node.module}' is not allowed."
    return None


def format_problem(template: ast.AST) -> str | None:
    if not (isinstance(template, ast.Constant) and isinstance(template.value, str)):
        return "'.format' is allowed only on a written string; use an f-string instead."
    try:
        fields = [field for _, field, _, _ in string.Formatter().parse(template.value) if field]
    except ValueError:
        return None
    if any("." in field or "[" in field for field in fields):
        return "format fields may not read attributes or items; use an f-string instead."
    return None


def allowed_roots() -> tuple[str, ...]:
    return tuple({os.path.normcase(os.path.abspath(path)) for path in (sys.prefix, sys.base_prefix, sys.exec_prefix)})


def install_audit_hook() -> None:
    roots = allowed_roots()

    def hook(event: str, args: tuple) -> None:
        if event.startswith(BLOCKED_EVENTS):
            raise PermissionError(f"'{event}' is not allowed in the kernel.")
        if event in PATH_EVENTS and args and isinstance(args[0], (str, bytes, os.PathLike)):
            if event == "open" and writes(args):
                raise PermissionError("Writing files is not allowed in the kernel.")
            path = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
            if not path.startswith(roots):
                raise PermissionError("Reading files is not allowed in the kernel.")

    sys.addaudithook(hook)


def writes(args: tuple) -> bool:
    mode = args[1] if len(args) > 1 and isinstance(args[1], str) else ""
    flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
    return any(letter in mode for letter in "wax+") or bool(flags & WRITE_FLAGS)
