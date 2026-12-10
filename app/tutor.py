"""ИИ-репетитор: промпт -> модель -> JSON-ответ.

Бэкенды (переменная окружения TUTOR_BACKEND):
  rule      — шаблонный ответ без модели; базовая линия и запасной ответ.
  hf        — transformers (локально / на Kaggle, для отладки). Модель: MODEL_ID.
  llamacpp  — llama-server (OpenAI-совместимый API) по адресу LLAMA_URL; так работает Docker-образ.

Защита от нулевых баллов (сломанный JSON, утечка, не тот язык):
  1. llama-server генерирует по JSON-схеме (grammar) — невалидный JSON невозможен;
  2. постобработка: 2–4 шага, непустые поля;
  3. проверка утечки и языка -> одна повторная генерация -> шаблонный ответ на нужном языке.

Промпт (build_messages) используется и при обучении в kaggle/train_tutor.ipynb —
меняете формат здесь, переобучайте модель.
"""

from __future__ import annotations

import csv
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.leak import is_same_answer, leaks_answer

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPTS = {lang: (ROOT / "prompts" / f"system_{lang}.txt").read_text(encoding="utf-8").strip()
                  for lang in ("ru", "kk")}
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"
KAZAKH_LETTERS = set("әғқңөұүһі")

# Схема ответа: llama-server превращает её в grammar, модель не может выйти за формат.
# maxLength ограничивает длину (и время генерации).
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string", "minLength": 10, "maxLength": 170},
        "hint_steps": {"type": "array", "minItems": 2, "maxItems": 4,
                       "items": {"type": "string", "minLength": 5, "maxLength": 130}},
        "check_question": {"type": "string", "minLength": 5, "maxLength": 130},
    },
    "required": ["diagnosis", "hint_steps", "check_question"],
    "additionalProperties": False,
}


@dataclass
class TutorAnswer:
    diagnosis: str
    hint_steps: list[str] = field(default_factory=list)
    check_question: str = ""

    def to_dict(self) -> dict:
        return {"diagnosis": self.diagnosis, "hint_steps": self.hint_steps,
                "check_question": self.check_question}

    def text(self) -> str:
        return " ".join([self.diagnosis, *self.hint_steps, self.check_question])


def lang_of(row: dict) -> str:
    return "kk" if row.get("language") == "kk" else "ru"


def looks_kazakh(text: str) -> bool:
    return any(ch in KAZAKH_LETTERS for ch in text.lower())


# ---------------------------------------------------------------- промпт

def load_fewshot(path: Path | None = None, k: int = 0) -> list[dict]:
    """k примеров с эталонами из train.csv. После дообучения не нужны (k=0, быстрее)."""
    path = path or ROOT / "data" / "train.csv"
    if k <= 0 or not path.exists():
        return []
    picked, seen = [], set()
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("ref_diagnosis") and row.get("is_correct") == "false" \
                    and row["language"] not in seen:
                picked.append(row)
                seen.add(row["language"])
            if len(picked) >= k:
                break
    return picked


def user_message(row: dict) -> str:
    right = is_same_answer(row["student_answer"], row["correct_answer"])
    if lang_of(row) == "kk":
        return (f"Пән: {row['subject']}\nЕсеп: {row['task']}\n"
                f"Дұрыс жауап: {row['correct_answer']}\nОқушының жауабы: {row['student_answer']}\n"
                + ("Оқушының жауабы дұрыс." if right else "Оқушының жауабы қате."))
    return (f"Предмет: {row['subject']}\nЗадача: {row['task']}\n"
            f"Верный ответ: {row['correct_answer']}\nОтвет ученика: {row['student_answer']}\n"
            + ("Ответ ученика верный." if right else "Ответ ученика неверный."))


def reference_json(row: dict) -> str:
    return json.dumps({
        "diagnosis": row["ref_diagnosis"],
        "hint_steps": [s.strip() for s in row["ref_hints"].split("|") if s.strip()],
        "check_question": row["ref_check"],
    }, ensure_ascii=False)


def build_messages(row: dict, fewshot: list[dict] | None = None) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPTS[lang_of(row)]}]
    for ex in fewshot or []:
        messages.append({"role": "user", "content": user_message(ex)})
        messages.append({"role": "assistant", "content": reference_json(ex)})
    messages.append({"role": "user", "content": user_message(row)})
    return messages


def render_prompt(messages: list[dict]) -> str:
    """Промпт в формате ChatML (Qwen) без «размышлений» — собираем сами, а не шаблоном сервера.

    Одна и та же строка идёт в обучение (kaggle/train_tutor.ipynb) и в llama-server
    (/completion), поэтому модель в Docker видит ровно то, на чём училась.
    """
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
    return "".join(parts) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


# ---------------------------------------------------------------- разбор и проверки

def parse_answer(raw: str) -> TutorAnswer | None:
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    hints = data.get("hint_steps", [])
    if isinstance(hints, str):
        hints = [hints]
    if not isinstance(data.get("diagnosis"), str) or not isinstance(hints, list):
        return None
    return TutorAnswer(data["diagnosis"].strip(), [str(h).strip() for h in hints if str(h).strip()],
                       str(data.get("check_question", "")).strip())


def remove_leaks(ans: TutorAnswer, row: dict) -> TutorAnswer:
    """Выкидываем части ответа, где модель всё-таки назвала верный ответ."""
    if is_same_answer(row["student_answer"], row["correct_answer"]):
        return ans
    correct, task = row["correct_answer"], row["task"]
    hints = [h for h in ans.hint_steps if not leaks_answer(h, correct, task)]
    diagnosis = ans.diagnosis if not leaks_answer(ans.diagnosis, correct, task) else ""
    check = ans.check_question if not leaks_answer(ans.check_question, correct, task) else ""
    return TutorAnswer(diagnosis, hints, check)


_EXTRA_STEP = {"ru": "Проверь каждое вычисление по отдельности.",
               "kk": "Әр есептеуді жеке-жеке тексер."}


def finalize(ans: TutorAnswer, row: dict) -> TutorAnswer | None:
    """Приводит ответ к ТЗ; None — если ответ использовать нельзя."""
    ans = remove_leaks(ans, row)
    hints = ans.hint_steps[:4]
    if len(hints) == 1:
        hints.append(_EXTRA_STEP[lang_of(row)])
    ans = TutorAnswer(ans.diagnosis, hints, ans.check_question)
    if not ans.diagnosis or not ans.check_question or len(ans.hint_steps) < 2:
        return None
    if looks_kazakh(ans.text()) != (lang_of(row) == "kk"):
        return None
    return ans


def rule_answer(row: dict) -> TutorAnswer:
    """Шаблонный ответ без модели — запасной вариант, всегда валиден."""
    kk = lang_of(row) == "kk"
    if is_same_answer(row["student_answer"], row["correct_answer"]):
        return TutorAnswer(
            "Жауабың дұрыс: шешу жолы мен есептеулер дұрыс орындалған." if kk
            else "Ответ верный: способ решения и вычисления выполнены правильно.",
            ["Шешу қадамдарын тағы бір рет түсіндіріп көр." if kk
             else "Попробуй ещё раз объяснить шаги своего решения.",
             "Қандай формула немесе ереже қолданғаныңды атап шық." if kk
             else "Назови формулу или правило, которое ты применил."],
            "Осы тәсіл басқа сандармен де жұмыс істей ме?" if kk
            else "Сработает ли твой способ с другими числами?")
    return TutorAnswer(
        "Жауабың дұрыс емес: шешудің бір қадамында қате бар." if kk
        else "Ответ неверный: в одном из шагов решения есть ошибка.",
        ["Тапсырманың шартын қайта оқы." if kk else "Перечитай условие задачи.",
         "Қандай формула немесе ереже қажет екенін анықта." if kk
         else "Определи, какая формула или правило здесь нужны.",
         "Әр қадамды жеке тексер." if kk else "Проверь каждый шаг по отдельности."],
        "Қай қадамда қателескеніңді таба аласың ба?" if kk
        else "На каком шаге могла появиться ошибка?")


# ---------------------------------------------------------------- бэкенды

class RuleBackend:
    def generate(self, row: dict, fewshot: list[dict], attempt: int = 0) -> str:
        return json.dumps(rule_answer(row).to_dict(), ensure_ascii=False)


class HFBackend:
    """transformers. На CPU медленно — для отладки; метрики считайте через llamacpp."""

    def __init__(self):
        import torch
        from transformers import AutoTokenizer

        model_id = os.getenv("MODEL_ID", DEFAULT_MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        try:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        except (ValueError, KeyError):
            # Qwen3.5 опубликована как image-text-to-text; текстовую часть грузим так
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()
        self.max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "320"))

    def generate(self, row: dict, fewshot: list[dict], attempt: int = 0) -> str:
        import torch

        prompt = render_prompt(build_messages(row, fewshot))
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        sample = attempt > 0
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=sample, temperature=0.7 if sample else None,
                                      top_p=0.9 if sample else None)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)


class LlamaCppBackend:
    """llama-server внутри Docker-образа, эндпоинт /completion с готовой строкой промпта.

    Шаблон чата сервера не используется: промпт строит render_prompt — так же, как при обучении.
    """

    def __init__(self):
        import requests

        self.session = requests.Session()
        self.url = os.getenv("LLAMA_URL", "http://127.0.0.1:8081") + "/completion"
        self.max_tokens = int(os.getenv("MAX_NEW_TOKENS", "320"))
        self.timeout = float(os.getenv("LLAMA_TIMEOUT", "25"))

    def generate(self, row: dict, fewshot: list[dict], attempt: int = 0) -> str:
        resp = self.session.post(self.url, timeout=self.timeout, json={
            "prompt": render_prompt(build_messages(row, fewshot)),
            "n_predict": self.max_tokens,
            "temperature": 0 if attempt == 0 else 0.7,
            "top_p": 0.9,
            "seed": 42 + attempt,
            "json_schema": ANSWER_SCHEMA,     # grammar: невалидный JSON невозможен
            "cache_prompt": True,
        })
        resp.raise_for_status()
        return resp.json()["content"]


BACKENDS = {"rule": RuleBackend, "hf": HFBackend, "llamacpp": LlamaCppBackend}


class Tutor:
    def __init__(self, backend: str | None = None, fewshot_k: int | None = None):
        name = backend or os.getenv("TUTOR_BACKEND", "rule")
        self.backend = BACKENDS[name]()
        k = int(os.getenv("FEWSHOT_K", "0")) if fewshot_k is None else fewshot_k
        self.fewshot = load_fewshot(k=k)
        # повторная генерация — только если первая уложилась в этот бюджет (лимит ТЗ — 30 с)
        self.retry_budget = float(os.getenv("RETRY_BUDGET_S", "9"))

    def answer(self, row: dict) -> tuple[TutorAnswer, str]:
        """Возвращает (ответ, сырой текст модели). Ответ всегда валиден по ТЗ."""
        start, raw = time.monotonic(), ""
        for attempt in range(2):
            try:
                raw = self.backend.generate(row, self.fewshot, attempt)
            except Exception as exc:  # noqa: BLE001 — сервис не должен падать
                raw = f"ERROR: {exc}"
                break
            parsed = parse_answer(raw)
            ans = finalize(parsed, row) if parsed else None
            if ans is not None:
                return ans, raw
            if time.monotonic() - start > self.retry_budget:
                break
        return rule_answer(row), raw
