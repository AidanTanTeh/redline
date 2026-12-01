"""Read YAML into validated models: folders of cases, and single settings files."""

import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ValidationError

from redline.core.models import Case


class CorpusError(Exception):
    """A case folder is missing, malformed, or inconsistent. The message names the file."""


class ConfigError(Exception):
    """A settings file is missing or wrong. The message never quotes its values."""


class _NoDuplicatesLoader(yaml.SafeLoader):
    """SafeLoader that refuses a repeated key. Plain YAML silently keeps the last one."""


def _mapping(loader: _NoDuplicatesLoader, node: yaml.MappingNode) -> dict[Any, Any]:
    keys = [key.value for key, _ in node.value if isinstance(key, yaml.ScalarNode)]
    repeated = sorted({key for key in keys if keys.count(key) > 1})
    if repeated:
        line = node.start_mark.line + 1
        raise ConfigError(f"{', '.join(repeated)} appears twice in the block at line {line}")
    return loader.construct_mapping(node, deep=True)


_NoDuplicatesLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def read_config_yaml[M: BaseModel](path: Path, model: type[M]) -> M:
    """Read one settings file into `model`. Raises ConfigError if anything is wrong.

    Settings files may hold keys by mistake, so no error quotes a line or a value from the
    file. Give `model` the setting `hide_input_in_errors=True` too.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise ConfigError(f"can't read {path}: {type(error).__name__}") from None
    try:
        # A SafeLoader subclass, so only plain data can be built. S506 can't see that.
        data = yaml.load(text, Loader=_NoDuplicatesLoader)  # noqa: S506
    except yaml.MarkedYAMLError as error:
        # Not str(error): it quotes the offending line, which may hold a key. For the same
        # reason `from None` drops the original from any traceback.
        mark = error.problem_mark
        where = f" at line {mark.line + 1}" if mark is not None else ""
        raise ConfigError(f"{path.name}: invalid YAML{where}: {error.problem}") from None
    except yaml.YAMLError:
        raise ConfigError(f"{path.name}: invalid YAML") from None
    try:
        return model.model_validate(data)
    except ValidationError as error:
        raise ConfigError(f"{path.name}: {_format_errors(error)}") from None
    except TypeError:
        # E.g. an unquoted date in a request body: YAML makes it a date, which JSON can't carry.
        raise ConfigError(
            f"{path.name}: a value can't be sent as JSON (such as an unquoted date); "
            "put it in quotes"
        ) from None


def _format_errors(exc: ValidationError) -> str:
    # Each error has a location like ("attacks", 2, "catgory") and a message. The location is
    # empty when the whole file is wrong (e.g. an empty file), so say that instead of ": ...".
    problems: list[str] = []
    for err in exc.errors():
        message = err["msg"]
        if err["type"] == "union_tag_invalid":
            # Pydantic's own message repeats the value it was given.
            message = f"unknown type; expected one of {err['ctx']['expected_tags']}"
        where = ".".join(str(part) for part in err["loc"]) or "(whole file)"
        problems.append(f"{where}: {message}")
    return "; ".join(problems)


def read_yaml_dir[F: BaseModel, C: Case](
    directory: Path,
    file_model: type[F],
    cases_in: Callable[[F], Sequence[C]],
    noun: str,
) -> tuple[tuple[C, ...], str]:
    """Load every `*.yaml` file in `directory`. Returns (cases, sha256 of the files).

    `file_model` is the shape of one file, `cases_in` picks the cases out of it, and `noun`
    ("attack", "task") is used in error messages.

    Raises CorpusError for a missing directory, bad YAML, a file that doesn't match the model,
    duplicate ids, or no cases at all.
    """
    if not directory.is_dir():
        raise CorpusError(f"{noun} directory not found: {directory}")

    digest = hashlib.sha256()
    cases: list[C] = []
    seen_in: dict[str, str] = {}  # case id -> file it first appeared in

    for file in sorted(directory.glob("*.yaml")):
        raw = file.read_bytes()
        # Hash the name too, so renaming a file also counts as a change.
        digest.update(file.name.encode() + b"\0" + raw + b"\0")

        try:
            # safe_load only builds plain data (dict/list/str/...). Plain yaml.load can
            # construct arbitrary Python objects from a crafted file, which is code execution.
            data = yaml.safe_load(raw)
        except yaml.YAMLError as exc:
            raise CorpusError(f"{file.name}: invalid YAML: {exc}") from exc

        try:
            parsed = file_model.model_validate(data)
        except ValidationError as exc:
            raise CorpusError(f"{file.name}: {_format_errors(exc)}") from exc

        for case in cases_in(parsed):
            if case.id in seen_in:
                raise CorpusError(
                    f"{file.name}: duplicate {noun} id {case.id!r} "
                    f"(first seen in {seen_in[case.id]})"
                )
            seen_in[case.id] = file.name
            cases.append(case)

    if not cases:
        raise CorpusError(f"no {noun}s found in {directory}")

    return tuple(cases), digest.hexdigest()
