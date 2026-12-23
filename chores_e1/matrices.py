"""Persistent E1 input sets, independent of the model and evaluation protocol."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import data


def _spec(config):
    return {"settings": [s.label for s in config.settings], "groups": list(config.groups),
            "n_base": config.n_base, "seed": config.seed,
            "paper_lambda": config.paper_lambda if "paper" in config.groups else None}


def _encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def matrix_path(config):
    """Use a published set if available, otherwise keep custom runs self-contained."""
    count = len(config.settings) * len(config.groups) * config.n_base
    scope = config.settings[0].label.replace("×", "x") if len(config.settings) == 1 else f"{len(config.settings)}sizes"
    tag = sha256(_encode(_spec(config))).hexdigest()[:12]
    name = f"{scope}_{count}_seed{config.seed}_{tag}.json"
    shared = Path("matrices") / name
    if shared.exists():
        return shared
    # Also find the published sets when the CLI is launched outside the checkout.
    published = Path(__file__).resolve().parents[1] / shared
    if published.is_file():
        return published
    output = Path(config.output_dir)
    root = output.parent if output.name == "runs" else output
    return root / shared


def _serialize(config):
    rows = [_encode(item.record()) for item in data.generate_instances(config)]
    payload = b",\n".join(rows)
    header = {"schema": 1, "inputs": _spec(config), "sha256": sha256(payload).hexdigest()}
    return _encode(header)[:-1] + b',\n"matrices":[\n' + payload + b'\n]}\n'


def _parse(config, content):
    dataset = json.loads(content)
    if dataset.get("schema") != 1 or dataset.get("inputs") != _spec(config):
        raise ValueError("Параметры файла матриц не совпадают с настройками эксперимента")
    rows = dataset["matrices"]
    if len(rows) != len(config.settings) * len(config.groups) * config.n_base:
        raise ValueError("Неверное число матриц")
    if sha256(b",\n".join(map(_encode, rows))).hexdigest() != dataset.get("sha256"):
        raise ValueError("Контрольная сумма матриц не совпадает")
    instances = []
    for setting in config.settings:
        for base_id in range(config.n_base):
            for group in config.groups:
                row = rows[len(instances)]
                if (row["setting"], row["base_id"], row["group"]) != (setting.label, base_id, group):
                    raise ValueError("Неверный порядок или идентификатор матрицы")
                weights = np.asarray(row["weights"])
                if weights.shape != (setting.n_agents, setting.n_items) or weights.dtype.kind not in "iu":
                    raise ValueError("Неверный размер матрицы или тип оценок")
                data.validate_weights(weights)
                weights.setflags(write=False)
                instances.append(data.Instance(setting, base_id, group, weights))
    return instances


def _ensure_file(config, path):
    path = Path(path) if path is not None else matrix_path(config)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        content = _serialize(config)
        stream = NamedTemporaryFile(dir=path.parent, delete=False)
        temporary = Path(stream.name)
        try:
            with stream:
                stream.write(content)
            path.hardlink_to(temporary)
        except FileExistsError:
            pass  # Another process completed this set first. Validate its file below.
        finally:
            temporary.unlink()
    return path


def prepare_matrices(config, path=None):
    """Publish a complete file once, without overwriting an existing set."""
    path = _ensure_file(config, path)
    _parse(config, path.read_bytes())
    return path


def read_matrix_set(config, path=None, *, expected_hash=None):
    """Explicit paths are read-only. Only a new automatic set may be generated."""
    path = Path(path) if path is not None else _ensure_file(config, None)
    content = path.read_bytes()
    digest = sha256(content).hexdigest()
    if expected_hash is not None and digest != expected_hash:
        raise ValueError("Файл матриц отличается от сохранённого прогона")
    return _parse(config, content), content, {"file": path.name, "sha256": digest}


def load_matrices(config, path=None):
    return read_matrix_set(config, path)[0]
