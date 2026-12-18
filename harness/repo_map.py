"""Build a bounded Python symbol map for prompt injection."""

import ast
import logging
import os
import re
from pathlib import Path

from .base_agent import IGNORED_PATH_NAMES


logger = logging.getLogger(__name__)


def extract_symbol_spans(path):
    path = Path(path)
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source, filename=str(path))
    except (OSError, SyntaxError, ValueError, RecursionError) as exc:
        logger.warning("Skipping %s while building repository map: %s", path, exc)
        return []

    symbols = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.append(
                {
                    "name": node.name,
                    "start_line": node.lineno,
                    "end_line": getattr(node, "end_lineno", node.lineno),
                    "kind": "class" if isinstance(node, ast.ClassDef) else "function",
                }
            )
    return sorted(symbols, key=lambda item: (item["start_line"], item["end_line"], item["name"]))


def extract_symbols(path):
    return [(item["name"], item["start_line"]) for item in extract_symbol_spans(path)]


def _python_files(root):
    root = Path(root).resolve()
    if root.is_file():
        return [root] if root.suffix == ".py" else []
    if not root.is_dir():
        return []

    files = []
    for directory, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(name for name in dirnames if name not in IGNORED_PATH_NAMES)
        for filename in sorted(filenames):
            if filename.endswith(".py") and not (Path(directory) / filename).is_symlink():
                files.append(Path(directory) / filename)
    return files


def _issue_keywords(issue_text):
    return set(re.findall(r"[a-z0-9]+", issue_text.lower()))


def _file_relevance(relative_path, keywords):
    path_parts = set(re.findall(r"[a-z0-9]+", relative_path.lower()))
    return len(keywords & path_parts)


def build_repo_map(root, token_budget=800, issue_text=""):
    root = Path(root).resolve()
    char_budget = max(0, int(token_budget)) * 4
    if char_budget == 0:
        return ""

    keywords = _issue_keywords(issue_text)
    entries = []
    for path in _python_files(root):
        try:
            relative_path = path.relative_to(root).as_posix()
        except ValueError:
            relative_path = path.name
        symbols = extract_symbol_spans(path)
        if not symbols:
            continue
        entries.append(
            (
                _file_relevance(relative_path, keywords),
                relative_path,
                [f"{relative_path}: {item['name']} ({item['start_line']})" for item in symbols],
            )
        )

    entries.sort(key=lambda item: (-item[0], item[1]))
    lines = []
    used = 0
    for _, _, file_lines in entries:
        for line in file_lines:
            additional = len(line) + (1 if lines else 0)
            if used + additional > char_budget:
                if not lines:
                    return line[:char_budget]
                return "\n".join(lines)
            lines.append(line)
            used += additional
    return "\n".join(lines)


def render_for_prompt(map_text):
    body = map_text.strip() or "(no Python symbols found)"
    return "Repository map (file: symbol (line)):\n" + body
