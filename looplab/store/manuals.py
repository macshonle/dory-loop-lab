"""Read verified source archives in place. Never render or execute the RST."""

import re
import tarfile
import textwrap
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

PYTHON = "Python-3.13.5.tar.xz"
CWE = "cwec_v5.0.xml.zip"
PINS = {
    PYTHON: (
        "https://www.python.org/ftp/python/3.13.5/" + PYTHON,
        "93e583f243454e6e9e4588ca2c2662206ad961659863277afcdb96801647d640",
        "PSF-2.0",
    ),
    CWE: (
        "https://cwe.mitre.org/data/xml/" + CWE,
        "bcda44c9abf61ff977f50c3c6649eea5a97a7b0626b0396c2c3ec4bfb973a3dc",
        "MITRE CWE Terms of Use",
    ),
}
_DIRECTIVE = re.compile(
    r"^( *)\.\. (?:py:)?(module|currentmodule|class|exception|function|method|"
    r"classmethod|staticmethod|awaitablefunction|awaitablemethod|decorator|"
    r"attribute|data)::\s*(.+)"
)
_SYMBOL = re.compile(r"([a-zA-Z_]\w*(?:\.\w+)*)(?=\(|$|\[)")
_BUILTINS = {"functions", "stdtypes", "constants", "exceptions"}


def _signatures(lines, i, indent):
    """Unwrap line continuations, retaining overloads and parallel names."""
    signatures = [_DIRECTIVE.match(lines[i])[3].strip()]
    i += 1
    while (
        i < len(lines) and lines[i].strip() and lines[i].startswith(" " * (indent + 1))
    ):
        line = lines[i].strip()
        if line.startswith((":", "..")):
            break
        last = signatures[-1]
        if last.endswith(("\\", ",")) or last.count("(") > last.count(")"):
            signatures[-1] = last.removesuffix("\\").rstrip() + " " + line
        else:
            signatures.append(line)
        i += 1
    return signatures, i


def _prose(lines, start, indent):
    # Consecutive directives may share a single explanation.
    while start < len(lines) and (match := _DIRECTIVE.match(lines[start])):
        if len(match[1]) != indent or match[2] in ("module", "currentmodule"):
            return ""
        _, start = _signatures(lines, start, indent)
    body = []
    for i in range(start, len(lines)):
        line = lines[i]
        if line.strip() and (
            len(line) - len(line.lstrip()) <= indent or _DIRECTIVE.match(line)
        ):
            break
        if line.lstrip().startswith(
            (">>>", ".. code", ".. doctest::", ".. testcode::", ".. literalinclude::")
        ):
            break
        if not body and (not line.strip() or re.match(r"^\s*:[\w-]+:(?:\s|$)", line)):
            continue
        body.append(line)
    return textwrap.dedent("\n".join(body)).strip()


def _chunks(header, body):
    """Keep the full qualified signature on every non-overlapping prose chunk."""
    room = 3500 - len(header) - 1
    if room < 1:
        raise ValueError("Oversize Python signature")
    while len(body) > room:
        cut = body.rfind("\n", room // 2, room + 1)
        if cut < 0:
            cut = body.rfind(" ", room // 2, room + 1)
        if cut < 0:
            cut = room
        yield header + "\n" + body[:cut].rstrip()
        body = body[cut:].lstrip()
    yield (header + "\n" + body).rstrip()


def python_rows(path, rst):
    """Index documented names using module directives and indented class scope."""
    lines = rst.expandtabs(8).splitlines()
    module = "builtins" if Path(path).stem in _BUILTINS else ""
    classes = []
    declared = set()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        while classes and classes[-1][0] >= indent:
            classes.pop()
        match = _DIRECTIVE.match(line)
        if not match:
            continue
        kind = match[2]
        if kind in ("module", "currentmodule"):
            module = match[3].strip()
            if module == "None":
                module = ""
            classes.clear()
            continue
        signatures, start = _signatures(lines, i, indent)
        body = _prose(lines, start, indent)
        enclosing_class = None
        for index, sig in enumerate(signatures):
            if not (symbol := _SYMBOL.match(sig)):
                continue  # wildcard names and operator patterns are not exact symbols
            name = symbol[1]
            prefix = module
            if classes and "." not in name:
                prefix = classes[-1][1]
            # datetime.datetime.now and socket.socket.accept legitimately
            # repeat a module name. Explicit submodule paths do not.
            elif name.startswith(module + ".") and f"{module}.{module}" not in declared:
                prefix = ""
            title = f"{prefix}.{name}" if prefix else name
            if kind in ("class", "exception"):
                declared.add(title)
                enclosing_class = enclosing_class or title
            for part, text in enumerate(_chunks(title + sig[symbol.end() :], body), 1):
                meta = {
                    "version": "3.13.5",
                    "kind": kind,
                    "module": module,
                    "signature": sig,
                    "path": path,
                    "line": i + 1,
                    "part": part,
                    "url": f"https://github.com/python/cpython/blob/v3.13.5/{path}#L{i + 1}",
                }
                yield f"py:{path}:{i + 1}:{index}:{part}", "python", title, text, meta
        if enclosing_class:
            classes.append((indent, enclosing_class))


def cwe_rows(stream):
    """Allowlist only the short description and structural classification."""
    ns = "{http://cwe.mitre.org/cwe-8}"
    events = ET.iterparse(stream, events=("start", "end"))
    _, root = next(events)
    if root.tag != ns + "Weakness_Catalog" or root.get("Version") != "5.0":
        raise ValueError("Expected the CWE 5.0 catalog")
    for event, node in events:
        if event != "end" or node.tag != ns + "Weakness":
            continue
        number = node.attrib["ID"]
        title = node.attrib["Name"]
        description = " ".join(node.findtext(ns + "Description", "").split())
        if not number.isdecimal() or len(description) > 3500:
            raise ValueError("Invalid CWE identifier or description")
        parents = {
            int(edge.attrib["CWE_ID"])
            for edge in node.findall(f"{ns}Related_Weaknesses/{ns}Related_Weakness")
            if edge.get("Nature") == "ChildOf"
        }
        meta = {
            "version": root.attrib["Version"],
            "date": root.attrib["Date"],
            "status": node.attrib["Status"],
            "abstraction": node.attrib["Abstraction"],
            "structure": node.attrib["Structure"],
            "parents": [f"CWE-{p}" for p in sorted(parents)],
            "url": f"https://cwe.mitre.org/data/definitions/{number}.html",
        }
        yield f"CWE-{number}", "cwe", title, description, meta
        node.clear()


def documents(root: Path):
    """Yield stable rows in the order of the two pinned archives."""
    with tarfile.open(root / PYTHON, "r|xz") as tar:
        for entry in tar:
            if entry.isfile() and re.fullmatch(
                r"Python-3\.13\.5/Doc/library/[^/]+\.rst", entry.name
            ):
                path = entry.name.split("/", 1)[1]
                yield from python_rows(
                    path, tar.extractfile(entry).read().decode("utf-8")
                )
    with (
        zipfile.ZipFile(root / CWE) as archive,
        archive.open("cwec_v5.0.xml") as stream,
    ):
        yield from cwe_rows(stream)
