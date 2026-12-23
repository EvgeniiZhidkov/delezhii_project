"""Package the dashboard and its fallback data for GitHub Pages."""
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from string import Template


SITE = Path(__file__).resolve().parent
ROOT = SITE.parent
PAGES = {
    "index": ("Прогоны", "Результаты экспериментов с дележом благ и обязанностей."),
    "compare": ("Сравнение", "Сравнение показателей двух прогонов E1 по размерам и типам оценок."),
    "project": ("О проекте", "Как устроен эксперимент E1 и что означают метрики справедливости и эффективности."),
    "examples": ("Примеры", "Проверка EF1 и сравнение дележей модели и Round-Robin."),
    "data": ("Статья и данные", "Методика статьи, генерация матриц и выборки E1."),
    "scaling": ("Размер задачи", "Как меняются показатели при разном числе участников и предметов."),
    "run": ("Результаты прогона", "Сравнение дележей, инструкции модели и файлы прогона."),
}


def render_page(page, layout):
    title, description = PAGES[page]
    active = "index" if page == "run" else page
    links = []
    for key, (label, _) in PAGES.items():
        if key == "run":
            continue
        href = "./" if key == "index" else f"{key}.html"
        current = ' aria-current="page"' if key == active else ""
        links.append(f'<a href="{href}"{current}>{label}</a>')
    scripts = []
    if page == "examples":
        scripts.append('<script src="examples.js" defer></script>')
    if page in ("run", "scaling"):
        scripts.append('<script src="scaling.js" defer></script>')
    if page in ("index", "compare"):
        scripts.append('<script src="compare.js" defer></script>')
    if page in ("index", "run", "scaling", "compare"):
        scripts.append('<script src="app.js" data-results="data.json" defer></script>')
    return layout.substitute(
        page=page, title=title, description=description,
        content=(SITE / f"{page}.html").read_text(encoding="utf-8"),
        navigation="\n        ".join(links), scripts="\n  ".join(scripts),
        dialog=(SITE / "dialog.html").read_text(encoding="utf-8") if page in ("examples", "run", "scaling") else "",
    )


DATA_FILES = {"results.csv", "public_results.csv", "scaling_summary.csv", "no_efx_chores.csv"}
PUBLIC_FILES = DATA_FILES | {
    "manifest.json", "model_details.json", "summary.csv", "radar_summary.csv", "bootstrap.csv",
    "answers.jsonl", "allocations.jsonl", "explanations.jsonl", "review_status.csv", "report.html",
    *(f"{scheme}_radar_{index}.pdf" for scheme in ("paper", "extended") for index in (1, 2)),
    *(f"scaling_{axis}_{kind}.png" for axis in ("paper", "n", "m") for kind in ("goods", "chores")),
}


def fallback_files(output):
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "runs/"], cwd=ROOT, text=True,
    )
    candidates = {
        path for path in map(Path, tracked.split("\0"))
        if len(path.parts) > 2 and path.name in PUBLIC_FILES and (ROOT / path).is_file()
    }
    run_folders = {path.parent for path in candidates if path.name in DATA_FILES}
    files = []
    for path in sorted(candidates):
        if path.parent not in run_folders:
            continue
        target = output / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, target)
        files.append(path.as_posix())
    return files


def run_profiles(files):
    """Index the public CSVs so the archive doesn't download every result table."""
    profiles = {}
    for filename in files:
        path = Path(filename)
        if path.name not in DATA_FILES:
            continue
        folder = path.parent.as_posix()
        if path.name == "no_efx_chores.csv":
            profiles.setdefault(folder, {"kinds": ["chores"]})
            continue
        if path.name == "scaling_summary.csv" and folder in profiles:
            continue
        kinds = set()
        heuristic = False
        with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("kind") in {"goods", "chores"}:
                    kinds.add(row["kind"])
                heuristic |= row.get("source") == "heuristic"
        profiles[folder] = {"kinds": sorted(kinds), "heuristic": heuristic}
    return profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    output = args.output.resolve()
    if SITE.is_relative_to(output):
        parser.error("--output must be a separate directory")
    output.mkdir(parents=True, exist_ok=True)
    assets = {filename: (SITE / filename).read_bytes() for filename in ("app.js", "scaling.js", "style.css", "shared.js", "examples.js", "compare.js")}
    published = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "matrices/*.json"], cwd=ROOT, text=True,
    )
    for filename in filter(None, published.split("\0")):
        target = output / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / filename, target)
    files = fallback_files(output)
    payload = (json.dumps({"files": files, "profiles": run_profiles(files)}, ensure_ascii=False) + "\n").encode("utf-8")
    revision = hashlib.sha256(payload + b"".join(assets.values())).hexdigest()[:12]
    data_file = f"data-{revision}.json"
    (output / "data.json").write_bytes(payload)
    (output / data_file).write_bytes(payload)
    versions = {}
    for filename, content in assets.items():
        asset = Path(filename)
        versioned = f"{asset.stem}-{revision}{asset.suffix}"
        (output / filename).write_bytes(content)
        (output / versioned).write_bytes(content)
        versions[filename] = versioned
    layout = Template((SITE / "layout.html").read_text(encoding="utf-8"))
    for page in PAGES:
        html = render_page(page, layout)
        for filename, versioned in versions.items():
            html = html.replace(f'"{filename}"', f'"{versioned}"')
        html = html.replace('data-results="data.json"', f'data-results="{data_file}"')
        (output / f"{page}.html").write_text(html, encoding="utf-8")
    (output / ".nojekyll").touch()
    print(f"GitHub Pages dashboard built at {output}")


if __name__ == "__main__":
    main()
