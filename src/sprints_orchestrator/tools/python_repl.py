"""Strictly Sandboxed Python REPL Tool for the Sprints Assessor Agent.

Hardened 4-Layer Security Architecture:
1. AST Static Gatekeeper on BOTH `code` AND `test_code`:
   - Strict module allowlist (blocks `os`, `sys`, `subprocess`, `ctypes`, `gc`, `inspect`, etc.)
   - Forbidden builtin calls (`eval`, `exec`, `open`, `getattr`, `globals`, `__import__`, etc.)
   - Forbidden dunder/frame introspection attributes (`__subclasses__`, `__mro__`, `f_globals`, etc.)
   - Static DoS guards blocking absurd exponentiation/allocation literals (`"a" * 10**9`, `2 ** 10**7`)
2. Clean Subprocess Isolation (`python -I` with scrubbed environment — zero secret leakage).
3. Runtime Resource Caps (POSIX `RLIMIT_AS` / `RLIMIT_CPU` / `RLIMIT_FSIZE`, recursion & int-digit caps).
4. Hard Wall-Clock Timeout + Graceful `UnableToVerifyResponse` fallback.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import time
from typing import Any

from langchain_core.tools import tool

from sprints_orchestrator.config import DEFAULT_CONFIG
from sprints_orchestrator.schemas import SandboxExecutionResult, UnableToVerifyResponse


SAFE_IMPORT_ALLOWLIST = frozenset(
    {
        "math",
        "statistics",
        "collections",
        "itertools",
        "functools",
        "re",
        "string",
        "decimal",
        "fractions",
        "bisect",
        "heapq",
        "datetime",
        "typing",
    }
)

FORBIDDEN_IMPORTS = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "shutil",
        "pathlib",
        "ctypes",
        "importlib",
        "builtins",
        "http",
        "urllib",
        "requests",
        "httpx",
        "multiprocessing",
        "threading",
        "concurrent",
        "asyncio",
        "selectors",
        "signal",
        "pickle",
        "marshal",
        "pty",
        "fcntl",
        "resource",
        "webbrowser",
        "gc",
        "inspect",
        "code",
        "codecs",
        "io",
        "operator",
        "sysconfig",
        "posix",
        "nt",
        "tempfile",
        "glob",
        "linecache",
        "tokenize",
        "ast",
        "dis",
        "types",
        "weakref",
        "tracemalloc",
        "faulthandler",
        "atexit",
        "runpy",
        "pkgutil",
        "zipimport",
        "ssl",
        "ftplib",
        "smtplib",
        "telnetlib",
        "xmlrpc",
        "sqlite3",
    }
)

FORBIDDEN_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "input",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "breakpoint",
        "memoryview",
        "type",
        "object",
        "super",
        "classmethod",
        "staticmethod",
        "property",
        "help",
        "exit",
        "quit",
    }
)

FORBIDDEN_ATTRIBUTES = frozenset(
    {
        "__subclasses__",
        "__bases__",
        "__base__",
        "__mro__",
        "__globals__",
        "__builtins__",
        "__class__",
        "__code__",
        "__closure__",
        "__import__",
        "__dict__",
        "__loader__",
        "__spec__",
        "__func__",
        "__self__",
        "__wrapped__",
        "__reduce__",
        "__reduce_ex__",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
        "__init_subclass__",
        "gi_frame",
        "gi_code",
        "cr_frame",
        "cr_code",
        "ag_frame",
        "ag_code",
        "f_globals",
        "f_locals",
        "f_builtins",
        "f_back",
        "f_code",
        "tb_frame",
        "co_consts",
    }
)

_MAX_SAFE_EXPONENT = 10_000
_MAX_SAFE_SHIFT = 10_000
_MAX_SAFE_ALLOC_FACTOR = 5_000_000


def _const_int(node: ast.AST) -> int | None:
    """Evaluate a small constant integer AST expression safely (e.g. `10**9`)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        val = _const_int(node.operand)
        if val is None:
            return None
        return val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        base = _const_int(node.left)
        exp = _const_int(node.right)
        if base is not None and exp is not None and 0 <= exp <= 30 and abs(base) <= 1000:
            return int(base ** exp)
        if exp is not None and exp > 30 and base is not None and abs(base) >= 2:
            return _MAX_SAFE_ALLOC_FACTOR + 1
    return None


def audit_python_ast(code: str, *, context_label: str = "") -> str | None:
    """Inspect untrusted Python code via AST to block security escapes and DoS before execution.

    Args:
        code: Raw Python source code (learner submission OR unit test assertions).
        context_label: Optional prefix (e.g. `'test_code'`) for error messages.

    Returns:
        Violation description string if unsafe or invalid syntax, or None if the AST is clean.
    """
    prefix = f"[{context_label}] " if context_label else ""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {prefix}{exc.msg} (line {exc.lineno})"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in FORBIDDEN_IMPORTS or root_mod not in SAFE_IMPORT_ALLOWLIST:
                    return f"{prefix}Blocked forbidden import: '{root_mod}'"
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if not root_mod or root_mod in FORBIDDEN_IMPORTS or root_mod not in SAFE_IMPORT_ALLOWLIST:
                return f"{prefix}Blocked forbidden import from: '{root_mod or '.'}'"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return f"{prefix}Blocked forbidden builtin call: '{node.func.id}()'"
            if isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_ATTRIBUTES:
                return f"{prefix}Blocked forbidden dunder attribute call: '.{node.func.attr}()'"
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRIBUTES or (
                node.attr.startswith("__") and node.attr.endswith("__")
            ):
                return f"{prefix}Blocked forbidden dunder attribute access: '.{node.attr}'"
        elif isinstance(node, ast.Name):
            if node.id in ("__builtins__", "__import__", "__loader__", "__spec__"):
                return f"{prefix}Blocked forbidden identifier access: '{node.id}'"
        elif isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                exp = _const_int(node.right)
                if exp is not None and abs(exp) > _MAX_SAFE_EXPONENT:
                    return f"{prefix}Blocked resource-exhaustion exponentiation (** {exp})"
            elif isinstance(node.op, ast.LShift):
                shift = _const_int(node.right)
                if shift is not None and shift > _MAX_SAFE_SHIFT:
                    return f"{prefix}Blocked resource-exhaustion bit shift (<< {shift})"
            elif isinstance(node.op, ast.Mult):
                left_n = _const_int(node.left)
                right_n = _const_int(node.right)
                if (left_n is not None and abs(left_n) > _MAX_SAFE_ALLOC_FACTOR) or (
                    right_n is not None and abs(right_n) > _MAX_SAFE_ALLOC_FACTOR
                ):
                    return f"{prefix}Blocked potential memory-exhaustion multiplication"
    return None


def _build_safe_subprocess_env() -> dict[str, str]:
    """Build a minimal subprocess environment that never exposes host API keys or secrets."""
    keep_keys = (
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "TMP",
        "TEMP",
        "LANG",
        "LC_ALL",
        "PATH",
    )
    safe_env: dict[str, str] = {"PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
    for key in keep_keys:
        val = os.environ.get(key)
        if val is not None:
            safe_env[key] = val
    return safe_env


# Isolated runner script executed in a clean subprocess with restricted builtins & OS limits.
_SANDBOX_RUNNER = r"""
import bisect, collections, datetime, decimal, fractions, functools, heapq
import io, itertools, json, math, re, statistics, string, sys, typing
from contextlib import redirect_stdout, redirect_stderr

# Apply strict interpreter and OS-level memory/CPU/file limits before running untrusted code
sys.setrecursionlimit(250)
if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(4300)

try:
    import resource as _res
    _MEM_BYTES = 256 * 1024 * 1024
    try:
        _res.setrlimit(_res.RLIMIT_AS, (_MEM_BYTES, _MEM_BYTES))
    except Exception:
        pass
    try:
        _res.setrlimit(_res.RLIMIT_FSIZE, (0, 0))
    except Exception:
        pass
    try:
        _res.setrlimit(_res.RLIMIT_CPU, (4, 4))
    except Exception:
        pass
except Exception:
    pass

SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "filter": filter, "float": float, "int": int,
    "isinstance": isinstance, "len": len, "list": list, "map": map,
    "max": max, "min": min, "pow": pow, "print": print, "range": range,
    "reversed": reversed, "round": round, "set": set, "slice": slice,
    "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
    "chr": chr, "ord": ord, "divmod": divmod, "hex": hex, "bin": bin, "oct": oct,
    "Exception": Exception, "ValueError": ValueError, "TypeError": TypeError,
    "KeyError": KeyError, "IndexError": IndexError, "ZeroDivisionError": ZeroDivisionError,
    "AssertionError": AssertionError, "StopIteration": StopIteration, "RuntimeError": RuntimeError,
}

SAFE_MODULES = {
    "math": math, "statistics": statistics, "collections": collections,
    "itertools": itertools, "functools": functools, "re": re,
    "string": string, "decimal": decimal, "fractions": fractions,
    "bisect": bisect, "heapq": heapq, "datetime": datetime, "typing": typing,
}

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if root in SAFE_MODULES:
        return SAFE_MODULES[root]
    raise ImportError(f"Module '{name}' is not allowed in the Sprints sandbox.")

SAFE_BUILTINS["__import__"] = _safe_import

payload = json.loads(sys.stdin.read())
code = payload["code"]
test_code = payload.get("test_code", "")

stdout_buf = io.StringIO()
stderr_buf = io.StringIO()
env = {"__builtins__": SAFE_BUILTINS}
passed = 0
total = 0
ok = True
resource_blocked = False

try:
    with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
        exec(compile(code, "<learner_submission>", "exec"), env, env)
        if test_code.strip():
            for line in test_code.strip().splitlines():
                stmt = line.strip()
                if not stmt or stmt.startswith("#"):
                    continue
                total += 1
                try:
                    exec(compile(stmt, "<sprints_test>", "exec"), env, env)
                    passed += 1
                except AssertionError as ae:
                    detail = f" ({ae})" if str(ae) else ""
                    stderr_buf.write(f"Test failed: {stmt}{detail}\n")
                    ok = False
                except MemoryError:
                    stderr_buf.write("MemoryError: Memory limit exceeded during test execution.\n")
                    ok = False
                    resource_blocked = True
                    break
                except Exception as te:
                    stderr_buf.write(f"Test error on '{stmt}': {type(te).__name__}: {te}\n")
                    ok = False
except MemoryError:
    ok = False
    resource_blocked = True
    stderr_buf.write("MemoryError: Code exceeded sandbox memory limit.\n")
except RecursionError:
    ok = False
    stderr_buf.write("RecursionError: Maximum sandbox recursion depth exceeded.\n")
except Exception as exc:
    ok = False
    stderr_buf.write(f"{type(exc).__name__}: {exc}\n")

print(json.dumps({
    "success": ok and (total == 0 or passed == total),
    "stdout": stdout_buf.getvalue(),
    "stderr": stderr_buf.getvalue(),
    "passed_tests": passed,
    "total_tests": total,
    "resource_blocked": resource_blocked,
}))
"""


def run_sandboxed_python(
    code: str,
    test_code: str = "",
    timeout_seconds: float = DEFAULT_CONFIG.repl_timeout_seconds,
) -> SandboxExecutionResult:
    """Execute learner Python code and unit assertions in a hardened 4-layer sandbox.

    Audits BOTH `code` and `test_code` via AST before spawning an isolated `python -I`
    subprocess with scrubbed environment variables, memory/CPU caps, and a hard timeout.
    """
    t0 = time.perf_counter()

    # Layer 1A: Audit submitted learner code
    violation = audit_python_ast(code)
    if violation:
        is_syntax = violation.startswith("SyntaxError:")
        return SandboxExecutionResult(
            success=False,
            stderr=violation,
            execution_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            security_blocked=not is_syntax,
            violation_reason=None if is_syntax else violation,
        )

    # Layer 1B: Audit user-supplied test_code (closes AST bypass via Unit Asserts!)
    if test_code and test_code.strip():
        test_violation = audit_python_ast(test_code, context_label="test_code")
        if test_violation:
            is_syntax = test_violation.startswith("SyntaxError:")
            return SandboxExecutionResult(
                success=False,
                stderr=test_violation,
                execution_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                security_blocked=not is_syntax,
                violation_reason=None if is_syntax else test_violation,
            )

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _SANDBOX_RUNNER],
            input=json.dumps({"code": code, "test_code": test_code}),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
            env=_build_safe_subprocess_env(),
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if proc.returncode != 0 or not proc.stdout.strip():
            stderr_clean = proc.stderr.strip()[: DEFAULT_CONFIG.repl_max_output_chars]
            # OOM / SIGKILL / SIGXCPU signals from RLIMIT enforcement
            if proc.returncode in (-9, -24, 137, 152) or "MemoryError" in stderr_clean:
                fb = UnableToVerifyResponse(
                    component="python_repl",
                    reason="Sandboxed REPL terminated for exceeding memory or CPU resource limits.",
                    error_type="ResourceLimitExceeded",
                )
                return SandboxExecutionResult(
                    success=False,
                    stderr=stderr_clean or "Resource limit exceeded.",
                    execution_time_ms=elapsed_ms,
                    security_blocked=True,
                    violation_reason="Sandbox memory/CPU resource limit exceeded",
                    fallback=fb,
                )
            fb = UnableToVerifyResponse(
                component="python_repl",
                reason=f"Sandboxed REPL exited abnormally (code {proc.returncode}): {stderr_clean[:200]}",
                error_type="SandboxRuntimeError",
            )
            return SandboxExecutionResult(
                success=False,
                stderr=stderr_clean,
                execution_time_ms=elapsed_ms,
                fallback=fb,
            )

        data: dict[str, Any] = json.loads(proc.stdout.strip().splitlines()[-1])
        resource_blocked = bool(data.get("resource_blocked", False))
        return SandboxExecutionResult(
            success=bool(data["success"]),
            stdout=str(data["stdout"])[: DEFAULT_CONFIG.repl_max_output_chars],
            stderr=str(data["stderr"])[: DEFAULT_CONFIG.repl_max_output_chars],
            passed_tests=int(data["passed_tests"]),
            total_tests=int(data["total_tests"]),
            execution_time_ms=elapsed_ms,
            security_blocked=resource_blocked,
            violation_reason="Sandbox memory limit exceeded" if resource_blocked else None,
        )
    except subprocess.TimeoutExpired:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        fb = UnableToVerifyResponse(
            component="python_repl",
            reason=f"Code execution exceeded the {timeout_seconds}s sandbox timeout (possible infinite loop).",
            error_type="TimeoutExpired",
        )
        return SandboxExecutionResult(
            success=False,
            stderr=f"Execution timed out after {timeout_seconds}s.",
            execution_time_ms=elapsed_ms,
            security_blocked=True,
            violation_reason="Execution timeout exceeded",
            fallback=fb,
        )
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        fb = UnableToVerifyResponse(
            component="python_repl",
            reason=f"Unexpected Python REPL sandbox error: {exc}",
            error_type=type(exc).__name__,
        )
        return SandboxExecutionResult(
            success=False,
            stderr=str(exc),
            execution_time_ms=elapsed_ms,
            fallback=fb,
        )


@tool("execute_sandboxed_python")
def execute_sandboxed_python(code: str, test_code: str = "") -> dict[str, Any]:
    """Safely execute learner Python code against grading assertions in a strict sandbox."""
    return run_sandboxed_python(code=code, test_code=test_code).model_dump()
