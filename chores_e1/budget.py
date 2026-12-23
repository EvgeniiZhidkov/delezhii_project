"""Conservative DeepSeek cost accounting in CNY, shared by a run's workers."""
from decimal import Decimal
import json
from pathlib import Path
from threading import Condition

from .backends import CodexBackend, ConfiguredBackend, DeepSeekBackend


class BudgetBackend:
    """Reserve input and maximum output before dispatch. Never refund unknown usage."""

    def __init__(self, backend, config, directory, *, resume_from=None):
        self.backend = backend
        self.config = config
        self.version = getattr(backend, "version", None)
        self.limit = Decimal(str(config.api_budget_cny))
        self.path = Path(directory) / "budget.json"
        previous = Path(resume_from or directory) / self.path.name
        self.spent = Decimal(0)
        if previous.exists():
            # In-flight requests at an interruption may have been billed.
            self.spent = Decimal(json.loads(previous.read_text(encoding="utf-8"))["committed_cny"])
        self.reserved = Decimal(0)
        self.overrun = False
        self.condition = Condition()
        self._save()

    def _save(self):
        state = {key: format(value.normalize(), "f") for key, value in {
            "limit_cny": self.limit, "spent_or_unknown_cny": self.spent,
            "reserved_cny": self.reserved, "committed_cny": self.spent + self.reserved,
        }.items()}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def cost(self, inputs, outputs):
        return (inputs * Decimal(str(self.config.api_input_cny_per_million))
                + outputs * Decimal(str(self.config.api_output_cny_per_million))) / 1_000_000

    def _request(self, model, messages, invoke, cancel=None):
        if model.backend != "api":
            return invoke()
        if model.max_tokens is None:
            raise ValueError("Для контроля расходов задайте max_tokens")
        # UTF-8 bytes plus a framing allowance. This is a local bound estimate,
        # not a provider-side token counter or an account-level spending limit.
        estimate = 64 + sum(64 + len(text.encode("utf-8")) for text in messages)
        inputs = self.config.api_input_limit if len(messages) == 1 else self.config.explanation_input_limit
        if estimate > inputs:
            raise RuntimeError(f"Оценка длины входа {estimate} превышает лимит {inputs}")
        amount = self.cost(inputs, model.max_tokens)
        with self.condition:
            while self.spent + self.reserved + amount > self.limit and not self.overrun:
                if self.spent + amount > self.limit:
                    raise RuntimeError(f"Недостаточно бюджета DeepSeek для следующего запроса. Лимит {self.limit} CNY")
                if cancel is not None and cancel.is_set():
                    raise RuntimeError("Запрос отменён")
                self.condition.wait(timeout=0.25)
            if self.overrun:
                raise RuntimeError("API сообщил расход выше резерва. Проверьте лимиты токенов")
            self.reserved += amount
            self._save()
        charge = amount
        try:
            reply = invoke()
            usage = reply.usage or {}
            counts = usage.get("prompt_tokens"), usage.get("completion_tokens")
            if all(type(n) is int and n >= 0 for n in counts):
                charge = self.cost(*counts)
                if counts[0] > inputs or counts[1] > model.max_tokens:
                    with self.condition:
                        self.overrun = True
                    raise RuntimeError("API сообщил расход выше резерва. Проверьте лимиты токенов")
            return reply
        finally:
            with self.condition:
                self.reserved -= amount
                self.spent += charge
                self._save()
                self.condition.notify_all()

    def __call__(self, prompt, model, call_dir, *, cancel=None):
        kwargs = {"cancel": cancel} if isinstance(self.backend, (CodexBackend, ConfiguredBackend, DeepSeekBackend)) else {}
        return self._request(model, [prompt], lambda: self.backend(prompt, model, call_dir, **kwargs), cancel)

    def explain(self, prompt, model, original_call, call_dir):
        messages = [(original_call / name).read_text(encoding="utf-8") for name in ("prompt.txt", "reply.txt")]
        return self._request(model, [*messages, prompt],
                             lambda: self.backend.explain(prompt, model, original_call, call_dir))


def with_budget(backend, config, directory, *, resume_from=None):
    if config.api_budget_cny is None or isinstance(backend, BudgetBackend):
        return backend
    return BudgetBackend(backend, config, directory, resume_from=resume_from)
