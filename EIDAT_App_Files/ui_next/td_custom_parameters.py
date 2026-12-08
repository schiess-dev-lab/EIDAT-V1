"""User-built ("custom") Test Data parameters.

A custom parameter is either a constant (for example a throat area for one
serial) or an equation built from other parameters. This module holds the pure
logic: the definition model, its JSON storage in the project folder, and a safe
equation parser / evaluator. Writing the results into the project cache lives in
``backend.py`` (``td_apply_custom_parameters``).

Equation syntax
---------------
* Reference a parameter by its displayed name in square brackets:
  ``[Chamber Pressure]``. Names without spaces or symbols may be written bare:
  ``A_throat``.
* Operators: ``+ - * / ^`` (``**`` also works) and parentheses.
* Functions: see ``TD_CUSTOM_PARAMETER_FUNCTIONS``.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import uuid
from pathlib import Path
from typing import Mapping, Sequence

TD_CUSTOM_PARAMETERS_FILENAME = "td_custom_parameters.json"

TD_CUSTOM_KIND_CONSTANT = "constant"
TD_CUSTOM_KIND_EQUATION = "equation"
TD_CUSTOM_KINDS = (TD_CUSTOM_KIND_CONSTANT, TD_CUSTOM_KIND_EQUATION)

TD_CUSTOM_RUN_TYPE_ALL = "all"
TD_CUSTOM_RUN_TYPES = (TD_CUSTOM_RUN_TYPE_ALL, "PM", "SS")

# name -> short help text (shown in the builder).
TD_CUSTOM_PARAMETER_FUNCTIONS: dict[str, str] = {
    "abs": "abs(x)  absolute value",
    "sqrt": "sqrt(x)  square root",
    "exp": "exp(x)  e^x",
    "ln": "ln(x)  natural log",
    "log": "log(x)  natural log",
    "log10": "log10(x)  base-10 log",
    "sin": "sin(x)  x in radians",
    "cos": "cos(x)  x in radians",
    "tan": "tan(x)  x in radians",
    "pow": "pow(x, y)  x to the power y",
    "min": "min(a, b)  smaller of the two at each point; min(x) = lowest value in the sequence",
    "max": "max(a, b)  larger of the two at each point; max(x) = highest value in the sequence",
    "mean": "mean(x)  average of x over the sequence (single number)",
}
TD_CUSTOM_PARAMETER_CONSTANTS: dict[str, float] = {"pi": math.pi}

_BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")
_SLOT_RE = re.compile(r"^__p(\d+)__$")
_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod)
_ALLOWED_UNARYOPS = (ast.UAdd, ast.USub)


class TDCustomParameterError(ValueError):
    """Raised for an invalid definition or equation; the message is user-facing."""


def norm_name(value: object) -> str:
    """Same normalisation the rest of the app uses to compare parameter names."""
    return "".join(ch.lower() for ch in str(value or "").strip() if ch.isalnum())


def custom_parameters_path(project_dir: Path) -> Path:
    return Path(project_dir).expanduser() / TD_CUSTOM_PARAMETERS_FILENAME


# ---------------------------------------------------------------------------
# Equations
# ---------------------------------------------------------------------------


class CompiledExpression:
    __slots__ = ("source", "tree", "refs", "_slot_names")

    def __init__(self, source: str, tree: ast.Expression, refs: list[str], slot_names: dict[str, str]):
        self.source = source
        self.tree = tree
        self.refs = refs  # referenced parameter names, first-seen order, as written
        self._slot_names = slot_names  # python identifier -> parameter name as written

    def evaluate(self, values: Mapping[str, object]):
        """Evaluate with ``values`` keyed by ``norm_name(parameter)``.

        Values are floats or numpy arrays (all arrays the same length). Returns a
        float or a numpy array.
        """
        import numpy as np  # type: ignore

        def _value_for(identifier: str):
            name = self._slot_names.get(identifier, identifier)
            key = norm_name(name)
            if key not in values:
                raise TDCustomParameterError(f"No value for parameter '{name}'.")
            return values[key]

        def _reduce_or_pair(reducer, pairwise, args):
            if len(args) == 1:
                arr = np.asarray(args[0], dtype=float)
                if arr.ndim == 0:
                    return float(arr)
                finite = arr[np.isfinite(arr)]
                return float(reducer(finite)) if finite.size else float("nan")
            out = args[0]
            for other in args[1:]:
                out = pairwise(out, other)
            return out

        def _call(name: str, args: list):
            if name in ("min", "max", "mean"):
                if not args:
                    raise TDCustomParameterError(f"{name}() needs at least one argument.")
                if name == "mean":
                    if len(args) != 1:
                        raise TDCustomParameterError("mean() takes exactly one argument.")
                    return _reduce_or_pair(np.mean, None, args)
                if name == "min":
                    return _reduce_or_pair(np.min, np.minimum, args)
                return _reduce_or_pair(np.max, np.maximum, args)
            if name == "pow":
                if len(args) != 2:
                    raise TDCustomParameterError("pow() takes exactly two arguments.")
                return np.power(np.asarray(args[0], dtype=float), args[1])
            if len(args) != 1:
                raise TDCustomParameterError(f"{name}() takes exactly one argument.")
            func = {
                "abs": np.abs,
                "sqrt": np.sqrt,
                "exp": np.exp,
                "ln": np.log,
                "log": np.log,
                "log10": np.log10,
                "sin": np.sin,
                "cos": np.cos,
                "tan": np.tan,
            }[name]
            return func(np.asarray(args[0], dtype=float))

        def _eval(node):
            if isinstance(node, ast.Expression):
                return _eval(node.body)
            if isinstance(node, ast.Constant):
                return float(node.value)
            if isinstance(node, ast.Name):
                if node.id in TD_CUSTOM_PARAMETER_CONSTANTS and node.id not in self._slot_names:
                    return float(TD_CUSTOM_PARAMETER_CONSTANTS[node.id])
                return _value_for(node.id)
            if isinstance(node, ast.UnaryOp):
                operand = _eval(node.operand)
                return -operand if isinstance(node.op, ast.USub) else operand
            if isinstance(node, ast.BinOp):
                left = np.asarray(_eval(node.left), dtype=float)
                right = np.asarray(_eval(node.right), dtype=float)
                if isinstance(node.op, ast.Add):
                    return left + right
                if isinstance(node.op, ast.Sub):
                    return left - right
                if isinstance(node.op, ast.Mult):
                    return left * right
                if isinstance(node.op, ast.Div):
                    return left / right
                if isinstance(node.op, ast.Pow):
                    return np.power(left, right)
                return np.mod(left, right)
            if isinstance(node, ast.Call):
                return _call(node.func.id, [_eval(arg) for arg in node.args])  # type: ignore[attr-defined]
            raise TDCustomParameterError("Unsupported expression.")

        with np.errstate(all="ignore"):
            result = _eval(self.tree)
        arr = np.asarray(result, dtype=float)
        return float(arr) if arr.ndim == 0 else arr


def compile_expression(expression: object) -> CompiledExpression:
    source = str(expression or "").strip()
    if not source:
        raise TDCustomParameterError("The equation is empty.")
    slot_names: dict[str, str] = {}
    slot_by_key: dict[str, str] = {}

    def _slot(match: re.Match) -> str:
        name = str(match.group(1) or "").strip()
        key = norm_name(name)
        if not key:
            raise TDCustomParameterError("Empty parameter reference '[]' in the equation.")
        identifier = slot_by_key.get(key)
        if identifier is None:
            identifier = f"__p{len(slot_by_key)}__"
            slot_by_key[key] = identifier
            slot_names[identifier] = name
        return f" {identifier} "

    prepared = _BRACKET_RE.sub(_slot, source)
    if "[" in prepared or "]" in prepared:
        raise TDCustomParameterError("Unbalanced '[' or ']' in the equation.")
    prepared = prepared.replace("^", "**")
    try:
        tree = ast.parse(prepared.strip(), mode="eval")
    except SyntaxError as exc:
        raise TDCustomParameterError(
            "The equation could not be read. Put parameter names in [square brackets] "
            f"and check the operators and parentheses. ({exc.msg})"
        ) from None

    refs: list[str] = []
    seen: set[str] = set()

    def _add_ref(name: str) -> None:
        key = norm_name(name)
        if key and key not in seen:
            seen.add(key)
            refs.append(name)

    for node in ast.walk(tree):
        if isinstance(node, (ast.Expression, ast.Load)):
            continue
        if isinstance(node, _ALLOWED_BINOPS + _ALLOWED_UNARYOPS):
            continue
        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, _ALLOWED_BINOPS):
                raise TDCustomParameterError("Only + - * / ^ are supported as operators.")
            continue
        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, _ALLOWED_UNARYOPS):
                raise TDCustomParameterError("Only + and - are supported as signs.")
            continue
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise TDCustomParameterError("Only numbers and parameter names are allowed in the equation.")
            continue
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in TD_CUSTOM_PARAMETER_FUNCTIONS:
                func_name = getattr(node.func, "id", "?")
                raise TDCustomParameterError(
                    f"Unknown function '{func_name}'. Available: {', '.join(sorted(TD_CUSTOM_PARAMETER_FUNCTIONS))}."
                )
            if node.keywords:
                raise TDCustomParameterError("Named arguments are not supported in functions.")
            continue
        if isinstance(node, ast.Name):
            continue
        raise TDCustomParameterError("The equation uses something that is not supported (only math is allowed).")

    function_name_nodes = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Name) or id(node) in function_name_nodes:
            continue
        if node.id in slot_names:
            _add_ref(slot_names[node.id])
        elif node.id in TD_CUSTOM_PARAMETER_CONSTANTS:
            continue
        elif _SLOT_RE.match(node.id):
            raise TDCustomParameterError("The equation could not be read.")
        else:
            _add_ref(node.id)
    return CompiledExpression(source, tree, refs, slot_names)


# ---------------------------------------------------------------------------
# Definitions
# ---------------------------------------------------------------------------


def _to_float(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        text = str(value).strip().replace(",", "")
        if not text:
            return None
        try:
            number = float(text)
        except Exception:
            return None
    return number if math.isfinite(number) else None


def normalize_run_type(value: object) -> str:
    key = norm_name(value)
    if key in {"pm", "pulsemode", "pulsedmode", "pulsed", "pulse", "pmonly"}:
        return "PM"
    if key in {"ss", "steadystate", "steady", "ssonly"}:
        return "SS"
    return TD_CUSTOM_RUN_TYPE_ALL


def normalize_definition(raw: Mapping[str, object] | None) -> dict[str, object]:
    """Coerce a stored / edited definition into the canonical shape (no validation)."""
    item = dict(raw or {})
    kind = str(item.get("kind") or "").strip().lower()
    if kind not in TD_CUSTOM_KINDS:
        kind = TD_CUSTOM_KIND_EQUATION if str(item.get("expression") or "").strip() else TD_CUSTOM_KIND_CONSTANT
    return {
        "id": str(item.get("id") or "").strip() or uuid.uuid4().hex[:12],
        "name": re.sub(r"\s+", " ", str(item.get("name") or "").strip()),
        "units": str(item.get("units") or "").strip(),
        "kind": kind,
        "value": _to_float(item.get("value")),
        "expression": str(item.get("expression") or "").strip(),
        # "" = every serial; otherwise exactly one serial.
        "serial": str(item.get("serial") or "").strip(),
        "run_type": normalize_run_type(item.get("run_type")),
        "enabled": bool(item.get("enabled", True)),
        "notes": str(item.get("notes") or "").strip(),
        # Equation references that point at a measured parameter (see relink_definitions).
        "links": normalize_links(item.get("links")),
    }


def normalize_links(raw: object) -> dict[str, dict[str, object]]:
    """``norm_name(reference) -> {"name": displayed name, "raw_names": [source names]}``."""
    links: dict[str, dict[str, object]] = {}
    if not isinstance(raw, Mapping):
        return links
    for key, value in raw.items():
        if not isinstance(value, Mapping):
            continue
        name = str(value.get("name") or "").strip()
        ref_key = norm_name(key) or norm_name(name)
        raw_names = sorted(
            {str(item).strip() for item in (value.get("raw_names") or []) if str(item).strip()},
            key=str.casefold,
        )
        if ref_key and name:
            links[ref_key] = {"name": name, "raw_names": raw_names}
    return links


_BARE_NAME_RE = re.compile(r"(?<![\w.])([A-Za-z_]\w*)(?!\s*\()")


def rewrite_references(expression: object, renames: Mapping[str, object] | None) -> str:
    """Point references at new names. ``renames`` maps ``norm_name(old)`` -> new name."""
    source = str(expression or "")
    wanted = {
        norm_name(old): str(new).strip()
        for old, new in dict(renames or {}).items()
        if norm_name(old) and str(new).strip()
    }
    if not source or not wanted:
        return source
    reserved = set(TD_CUSTOM_PARAMETER_FUNCTIONS) | set(TD_CUSTOM_PARAMETER_CONSTANTS)

    def _bare(match: re.Match) -> str:
        identifier = str(match.group(1))
        new_name = None if identifier in reserved else wanted.get(norm_name(identifier))
        return f"[{new_name}]" if new_name else identifier

    parts: list[str] = []
    position = 0
    for match in _BRACKET_RE.finditer(source):
        parts.append(_BARE_NAME_RE.sub(_bare, source[position:match.start()]))
        new_name = wanted.get(norm_name(match.group(1)))
        parts.append(f"[{new_name}]" if new_name else match.group(0))
        position = match.end()
    parts.append(_BARE_NAME_RE.sub(_bare, source[position:]))
    return "".join(parts)


def relink_definitions(
    definitions: Sequence[Mapping[str, object]] | None,
    source_parameters: Sequence[Mapping[str, object]] | None,
) -> tuple[list[dict[str, object]], list[str]]:
    """Tie equation references to the measured parameters they name.

    ``source_parameters`` is the current list of measured parameters, each
    ``{"name": displayed name, "raw_names": [source names]}``. Every reference
    that names one of them is recorded in the definition's ``links`` together
    with the source names behind it. When a linked displayed name has since been
    renamed, the equation is rewritten to the new name. Returns the definitions
    and one user-facing line per rewritten reference.
    """
    rows = [normalize_definition(item) for item in (definitions or [])]
    by_display: dict[str, dict[str, object]] = {}
    by_raw: dict[str, list[dict[str, object]]] = {}
    for item in source_parameters or []:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name") or "").strip()
        key = norm_name(name)
        if not key:
            continue
        entry = by_display.setdefault(key, {"name": name, "raw_names": set()})
        for raw_name in item.get("raw_names") or []:
            raw_text = str(raw_name or "").strip()
            if not raw_text:
                continue
            entry["raw_names"].add(raw_text)  # type: ignore[union-attr]
            bucket = by_raw.setdefault(norm_name(raw_text), [])
            if entry not in bucket:
                bucket.append(entry)
    changes: list[str] = []
    if not by_display:
        return rows, changes
    custom_keys = {norm_name(row["name"]) for row in rows if norm_name(row["name"])}

    def _link(entry: Mapping[str, object]) -> dict[str, object]:
        return {
            "name": str(entry["name"]),
            "raw_names": sorted(entry["raw_names"], key=str.casefold),  # type: ignore[arg-type]
        }

    for row in rows:
        if row["kind"] != TD_CUSTOM_KIND_EQUATION:
            row["links"] = {}
            continue
        try:
            compiled = compile_expression(row["expression"])
        except TDCustomParameterError:
            continue
        old_links = normalize_links(row.get("links"))
        new_links: dict[str, dict[str, object]] = {}
        renames: dict[str, str] = {}
        for ref in compiled.refs:
            key = norm_name(ref)
            if key in custom_keys:
                continue
            entry = by_display.get(key)
            if entry is not None:
                new_links[key] = _link(entry)
                continue
            if key in by_raw:
                continue  # written as a source name; nothing to follow
            old = old_links.get(key)
            if old is None:
                continue
            targets: dict[str, dict[str, object]] = {}
            for raw_name in old.get("raw_names") or []:
                for candidate in by_raw.get(norm_name(raw_name)) or []:
                    targets[norm_name(candidate["name"])] = candidate
            if len(targets) == 1:
                target_key, target = next(iter(targets.items()))
                if target_key not in custom_keys:
                    renames[key] = str(target["name"])
                    new_links[target_key] = _link(target)
                    changes.append(f"'{row['name']}': [{ref}] now follows the renamed parameter [{target['name']}]")
                    continue
            new_links[key] = old
        if renames:
            row["expression"] = rewrite_references(row["expression"], renames)
        row["links"] = new_links
    return rows, changes


def definition_scope_text(definition: Mapping[str, object]) -> str:
    serial = str(definition.get("serial") or "").strip() or "All serials"
    run_type = str(definition.get("run_type") or TD_CUSTOM_RUN_TYPE_ALL)
    run_text = "PM + SS" if run_type == TD_CUSTOM_RUN_TYPE_ALL else f"{run_type} only"
    return f"{serial} / {run_text}"


def _dependency_order(names_to_refs: Mapping[str, set[str]]) -> list[str]:
    """Topological order of custom names (keys are norm names). Raises on a loop."""
    order: list[str] = []
    state: dict[str, int] = {}

    def _visit(key: str, trail: list[str]) -> None:
        if state.get(key) == 2:
            return
        if state.get(key) == 1:
            raise TDCustomParameterError(
                "Custom parameters reference each other in a loop: " + " -> ".join(trail + [key])
            )
        state[key] = 1
        for ref in sorted(names_to_refs.get(key) or set()):
            if ref in names_to_refs:
                _visit(ref, trail + [key])
        state[key] = 2
        order.append(key)

    for key in names_to_refs:
        _visit(key, [])
    return order


def validate_definitions(
    definitions: Sequence[Mapping[str, object]] | None,
    *,
    source_parameter_names: Sequence[object] | None = None,
) -> list[str]:
    """Return user-facing problems (empty list = OK).

    ``source_parameter_names`` are names that already exist in the test data; a
    custom parameter may not reuse one, and equation references are checked
    against them when the list is given.
    """
    errors: list[str] = []
    rows = [normalize_definition(item) for item in (definitions or [])]
    source_keys = {norm_name(value) for value in (source_parameter_names or []) if norm_name(value)}
    reserved = set(TD_CUSTOM_PARAMETER_FUNCTIONS) | set(TD_CUSTOM_PARAMETER_CONSTANTS)
    custom_keys = {norm_name(row["name"]) for row in rows if norm_name(row["name"])}
    refs_by_name: dict[str, set[str]] = {}
    seen_scopes: set[tuple[str, str, str]] = set()
    for index, row in enumerate(rows, start=1):
        name = str(row["name"])
        label = f"'{name}'" if name else f"Row {index}"
        key = norm_name(name)
        if not key:
            errors.append(f"Row {index}: the parameter needs a name.")
            continue
        if "[" in name or "]" in name:
            errors.append(f"{label}: the name cannot contain [ or ].")
        if name.lower() in reserved:
            errors.append(f"{label}: that name is reserved for a function or constant.")
        if key in source_keys:
            errors.append(f"{label}: a parameter with that name already exists in the test data. Pick another name.")
        scope = (key, str(row["serial"]).casefold(), str(row["run_type"]))
        if scope in seen_scopes:
            errors.append(f"{label}: defined twice for the same scope ({definition_scope_text(row)}).")
        seen_scopes.add(scope)
        refs_by_name.setdefault(key, set())
        if row["kind"] == TD_CUSTOM_KIND_CONSTANT:
            if row["value"] is None:
                errors.append(f"{label} ({definition_scope_text(row)}): enter a numeric value.")
            continue
        try:
            compiled = compile_expression(row["expression"])
        except TDCustomParameterError as exc:
            errors.append(f"{label}: {exc}")
            continue
        for ref in compiled.refs:
            ref_key = norm_name(ref)
            if ref_key == key:
                errors.append(f"{label}: the equation cannot reference itself.")
                continue
            if ref_key in custom_keys:
                refs_by_name[key].add(ref_key)
            elif source_parameter_names is not None and ref_key not in source_keys:
                errors.append(f"{label}: '{ref}' is not a known parameter.")
    if not errors:
        try:
            _dependency_order(refs_by_name)
        except TDCustomParameterError as exc:
            errors.append(str(exc))
    return errors


def load_definitions(project_dir: Path) -> list[dict[str, object]]:
    path = custom_parameters_path(project_dir)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    items = payload.get("parameters") if isinstance(payload, Mapping) else payload
    if not isinstance(items, list):
        return []
    rows = [normalize_definition(item) for item in items if isinstance(item, Mapping)]
    return [row for row in rows if str(row.get("name") or "").strip()]


def save_definitions(project_dir: Path, definitions: Sequence[Mapping[str, object]] | None) -> list[dict[str, object]]:
    rows = [normalize_definition(item) for item in (definitions or [])]
    path = custom_parameters_path(project_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps({"version": 1, "parameters": rows}, indent=2), encoding="utf-8")
    tmp_path.replace(path)
    return rows


def definitions_signature(definitions: Sequence[Mapping[str, object]] | None) -> str:
    """Stable hash of the enabled definitions ('' when there are none)."""
    rows = []
    for item in definitions or []:
        row = normalize_definition(item)
        if not row["enabled"] or not row["name"]:
            continue
        rows.append({key: row[key] for key in ("name", "units", "kind", "value", "expression", "serial", "run_type")})
    if not rows:
        return ""
    text = json.dumps(rows, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class DefinitionPlan:
    """Enabled definitions grouped by name, in dependency order, ready to evaluate."""

    def __init__(self, definitions: Sequence[Mapping[str, object]] | None):
        self.rows: list[dict[str, object]] = []
        self.compiled: dict[str, CompiledExpression] = {}
        self.problems: list[str] = []
        by_name: dict[str, list[dict[str, object]]] = {}
        refs_by_name: dict[str, set[str]] = {}
        for position, item in enumerate(definitions or []):
            row = normalize_definition(item)
            key = norm_name(row["name"])
            if not row["enabled"] or not key:
                continue
            row["_position"] = position
            if row["kind"] == TD_CUSTOM_KIND_CONSTANT:
                if row["value"] is None:
                    self.problems.append(f"'{row['name']}' ({definition_scope_text(row)}): no numeric value.")
                    continue
            else:
                try:
                    self.compiled[str(row["id"])] = compile_expression(row["expression"])
                except TDCustomParameterError as exc:
                    self.problems.append(f"'{row['name']}': {exc}")
                    continue
            self.rows.append(row)
            by_name.setdefault(key, []).append(row)
            refs_by_name.setdefault(key, set())
        for key, rows in by_name.items():
            for row in rows:
                compiled = self.compiled.get(str(row["id"]))
                if compiled is not None:
                    refs_by_name[key].update(norm_name(ref) for ref in compiled.refs)
        try:
            self.order = _dependency_order(refs_by_name)
        except TDCustomParameterError as exc:
            self.problems.append(str(exc))
            self.order = []
            by_name = {}
        self.by_name = by_name

    def pick(self, name_key: str, *, serial: object, run_type: object) -> dict[str, object] | None:
        """Most specific enabled definition of ``name_key`` for one sequence."""
        serial_key = str(serial or "").strip().casefold()
        obs_run_type = normalize_run_type(run_type)
        best: tuple[tuple[int, int, int], dict[str, object]] | None = None
        for row in self.by_name.get(name_key) or []:
            row_serial = str(row["serial"]).casefold()
            if row_serial and row_serial != serial_key:
                continue
            row_run_type = str(row["run_type"])
            if row_run_type != TD_CUSTOM_RUN_TYPE_ALL and row_run_type != obs_run_type:
                continue
            score = (
                1 if row_serial else 0,
                1 if row_run_type != TD_CUSTOM_RUN_TYPE_ALL else 0,
                int(row.get("_position") or 0),
            )
            if best is None or score > best[0]:
                best = (score, row)
        return best[1] if best else None
