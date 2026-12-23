"""Export scores, model names and example prompts used by the site."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path


RESULT_COLUMNS = (
    "setting", "n_agents", "n_items", "matrix_id", "seed", "base_id", "group", "kind", "source", "method",
    "repeat", "prompt_variant", "reference_origin", "valid", "ef1", "d", "envy", "total", "gap",
    "sd_ef", "sd_ef1", "efx_sd_ef1", "all_fair", "sd_envy", "sd_d", "sd_ef_pairs", "sd_ef1_pairs",
    "wrong_side_only", "goods_rule_only", "prop", "ef", "efx", "mms", "po", "mnw", "prop1",
    "prop_alpha", "ef_alpha", "ef1_alpha", "mms_alpha", "po_alpha", "sw_ratio",
    "nw_ratio", "nw_ratio_lower", "efx_alpha", "prop1_alpha",
    "finish_reason", "prompt_tokens", "completion_tokens", "reasoning_tokens",
    "initial_valid", "initial_ef1", "initial_finish_reason", "initial_max_tokens",
    "initial_prompt_tokens", "initial_output_tokens", "retested", "final_finish_reason", "final_max_tokens", "final_output_tokens",
)
TRIAL_COLUMNS = ("setting", "base_id", "group", "kind", "method", "repeat")
JOINT_METRICS = {"efx_sd_ef1": ("efx", "sd_ef1"), "all_fair": ("ef1", "efx", "sd_ef1")}


def trial_key(row):
    return tuple(str(row.get(column, "")) for column in TRIAL_COLUMNS)


def export_model_details(folder, *, journal=None):
    with (folder / "results.csv").open(encoding="utf-8", newline="") as source:
        model_trials = {
            trial_key(row) for row in csv.DictReader(source) if row.get("source") == "model"
        }
    if not model_trials:
        return None

    manifest = folder / "manifest.json"
    config = json.loads(manifest.read_text(encoding="utf-8"))["config"] if manifest.is_file() else {}
    configured = {model["label"]: model["model"] for model in config.get("models", ()) if model.get("model")}
    examples = {}
    observed = defaultdict(set)
    journal = journal if journal is not None else folder / "journal.jsonl"
    if journal.is_file():
        with journal.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("source") != "model" or trial_key(record) not in model_trials:
                    continue
                method = record["method"]
                names = record.get("backend", {}).get("resolved_models") or ()
                requested = record.get("model_config", {}).get("model")
                observed[method].update(names or ([requested] if requested else []))
                prompt = record.get("prompt")
                if isinstance(prompt, str) and prompt:
                    key = (method, record["kind"], record["setting"], record["group"])
                    examples.setdefault(key, {
                        **{column: record[column] for column in TRIAL_COLUMNS if column != "repeat"},
                        "text": prompt,
                    })
    model_names = {}
    for method in sorted({trial[4] for trial in model_trials}):
        name = " / ".join(sorted(observed[method])) or configured.get(method.split(" · ", 1)[0])
        if name:
            model_names[method] = name
    target = folder / "model_details.json"
    target.write_text(json.dumps({"model_names": model_names, "prompts": list(examples.values())},
                                 ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target


def export_results(folder):
    target = folder / "public_results.csv"
    with (folder / "results.csv").open(encoding="utf-8", newline="") as source:
        rows = csv.DictReader(source)
        fields = set(rows.fieldnames or ())
        derived = {name: keys for name, keys in JOINT_METRICS.items() if set(keys) <= fields}
        columns = [column for column in RESULT_COLUMNS if column in fields or column in derived]
        required = {"setting", "base_id", "group", "kind", "method"}
        if not required <= set(columns):
            raise ValueError(f"В {source.name} нет обязательных столбцов")
        with target.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, columns, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            for row in rows:
                for name, keys in derived.items():
                    checks = [row[key] for key in keys]
                    row[name] = all(value in {"True", "1"} for value in checks) if all(checks) else ""
                writer.writerow(row)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Папки прогонов с results.csv")
    args = parser.parse_args()
    for folder in args.runs:
        print(export_results(folder))
        details = export_model_details(folder)
        if details:
            print(details)


if __name__ == "__main__":
    main()
