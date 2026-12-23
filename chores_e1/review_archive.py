"""List missing final DeepSeek explanations. Only --send makes API calls."""
import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .backends import DeepSeekBackend
from .config import ExperimentConfig, ModelConfig
from .budget import with_budget
from .backfill_po import key


def records(path):
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)


def final_reviews(folder):
    final = {}
    for answer in records(folder / "answers.jsonl"):
        trial = key(answer)
        if trial not in final or answer["attempt"] > final[trial]["attempt"]:
            final[trial] = answer
    reviewed = set()
    for name in ("explanations.jsonl", "followups.jsonl"):
        for review in records(folder / name):
            answer = final.get(key(review))
            if (answer and not review.get("error") and review.get("is_final", True)
                    and review.get("finish_reason") != "length" and len(review["messages"]) == 4
                    and review["messages"][3]["content"]
                    and review["messages"][0]["content"] == answer["prompt"]
                    and review["attempt"] == answer["attempt"]
                    and review["messages"][1]["content"] == answer["raw_answer"]):
                reviewed.add(key(review))
    return final, reviewed


def missing(folder):
    final, reviewed = final_reviews(folder)
    with (folder / "public_results.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if (row["source"] == "model" and row["valid"] == "True"
                    and row["ef1"] == "False" and key(row) not in reviewed):
                answer = final[key(row)]
                if answer["valid"] and answer.get("finish_reason") != "length":
                    yield answer


def request_missing(folder, cases, model, backend):
    question = "Почему ты выбрал именно такое распределение?"
    with (folder / "followups.jsonl").open("a", encoding="utf-8") as out:
        for answer in cases:
            with TemporaryDirectory() as temp:
                path = Path(temp)
                (path / "prompt.txt").write_text(answer["prompt"], encoding="utf-8")
                (path / "reply.txt").write_text(answer["raw_answer"], encoding="utf-8")
                reply = backend.explain(question, model, path, path / "response")
            if reply.error or not reply.raw or reply.finish_reason == "length":
                raise RuntimeError(reply.error or "Неполный ответ на вопрос о распределении")
            entry = {k: answer[k] for k in ("setting", "group", "base_id", "kind", "method",
                                            "repeat", "attempt", "trial")}
            entry.update(is_final=True, prompted_ef1=False, retrospective=True, usage=reply.usage,
                         messages=[{"role": "user", "content": answer["prompt"]},
                                   {"role": "assistant", "content": answer["raw_answer"]},
                                   {"role": "user", "content": question},
                                   {"role": "assistant", "content": reply.raw}])
            print(json.dumps(entry, ensure_ascii=False), file=out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--send", action="store_true", help="Отправить платные запросы DeepSeek")
    parser.add_argument("--budget-cny", type=float, default=2, help="Лимит расходов на дополнительные разборы")
    args = parser.parse_args()
    config = json.loads((args.folder / "manifest.json").read_text(encoding="utf-8"))["config"]
    spec, = config["models"]
    model = ModelConfig(**spec)
    if model.backend != "api":
        parser.error("Нужен архив DeepSeek API")
    cases = list(missing(args.folder))
    print("Итоговых нарушений EF1 без объяснения —", len(cases))
    if args.send and cases:
        model = replace(model, max_tokens=8192)
        limits = ExperimentConfig(models=(model,), api_budget_cny=args.budget_cny, explanation_input_limit=4096)
        request_missing(args.folder, cases, model, with_budget(DeepSeekBackend(), limits, args.folder))
