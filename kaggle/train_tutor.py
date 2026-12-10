# %% [markdown]
# # AI-репетитор: дообучение Qwen3.5-0.8B (ru + kk) → GGUF
#
# Kaggle: **GPU T4 x2, Internet On**. Run All, время ≈ 1.5–2.5 ч.
#
# 1. Клонируем репозиторий команды: промпт берётся из `app/tutor.py`, тот же, что и в Docker-образе.
# 2. Собираем chat-датасет из `data/train.csv` (эталоны `ref_*`), язык system-промпта = язык записи.
# 3. LoRA SFT, loss только по ответу ассистента, thinking выключен.
# 4. merge → GGUF (llama.cpp той же версии, что в базовом образе) → квантование.
# 5. Проверка GGUF через llama-server + bench на `data/check.csv`.
#
# Результат: `/kaggle/working/model.gguf` → скачать в `models/model.gguf` и прикрепить к GitHub Release.

# %%
# >>> ЗАМЕНИТЕ на ссылку на ваш публичный репозиторий <<<
REPO_URL = "https://github.com/amanzolovalimhan-pixel/AI-education-hackaton-pavlodar-UNITS.git"
BASE_MODEL = "Qwen/Qwen3.5-0.8B"
LLAMA_TAG = "b13075"      # как в base/Dockerfile — одна версия llama.cpp для конвертации и запуска
QUANTS = {"model.gguf": "Q8_0", "model-q4.gguf": "Q4_K_M"}   # Q8_0 — качество, Q4_K_M — скорость
EPOCHS = 2                # val loss после 2 эпох уже ~0.008
LR = 2e-4
MAX_LEN = 1024
SEED = 42

# %%
import os, subprocess
os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # одна T4: проще и стабильнее
subprocess.run("pip install -q -U transformers peft accelerate datasets gguf sentencepiece protobuf",
               shell=True, check=True)
if not os.path.exists("repo"):
    subprocess.run(f"git clone --depth 1 {REPO_URL} repo", shell=True, check=True)

# %%
import sys, csv, json, random
sys.path.insert(0, "repo")
from app.tutor import build_messages, render_prompt, reference_json, parse_answer, finalize
from app.leak import leaks_answer, is_same_answer

rows = list(csv.DictReader(open("repo/data/train.csv", encoding="utf-8")))

def usable(r):
    hints = [s for s in r["ref_hints"].split("|") if s.strip()]
    if not (2 <= len(hints) <= 4) or not r["ref_diagnosis"] or not r["ref_check"]:
        return False                          # по ТЗ 2–4 шага
    text = " ".join([r["ref_diagnosis"], r["ref_hints"], r["ref_check"]])
    if not is_same_answer(r["student_answer"], r["correct_answer"]) and \
            leaks_answer(text, r["correct_answer"], r["task"]):
        return False                          # не учим модель утечкам
    return True

rows = [r for r in rows if usable(r)]
random.Random(SEED).shuffle(rows)
n_val = 60
val_rows, train_rows = rows[:n_val], rows[n_val:]
print("train", len(train_rows), "val", len(val_rows),
      "kk", sum(r["language"] == "kk" for r in train_rows))

# %%
import torch
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(BASE_MODEL)
END = "<|im_end|>\n"

def encode(r):
    # та же строка промпта, что отправляет app/tutor.py в llama-server (/completion)
    prompt = render_prompt(build_messages(r))
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(reference_json(r) + END, add_special_tokens=False)["input_ids"]
    ids = (p_ids + a_ids)[:MAX_LEN]
    labels = ([-100] * len(p_ids) + a_ids)[:MAX_LEN]     # loss только по ответу
    return {"input_ids": ids, "labels": labels}

print(render_prompt(build_messages(train_rows[0])) + reference_json(train_rows[0]))
train_ds = [encode(r) for r in train_rows]
val_ds = [encode(r) for r in val_rows]
print("max len", max(len(x["input_ids"]) for x in train_ds))

# %%
from peft import LoraConfig, get_peft_model

try:   # Qwen3.5 опубликована как image-text-to-text; сохраняем ту же структуру для конвертации
    from transformers import AutoModelForImageTextToText
    model = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)
except Exception as exc:
    print("fallback to CausalLM:", exc)
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)
model.to("cuda")

# LoRA только на линейные слои языковой части (не на vision-энкодер)
LEAVES = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
          "in_proj_qkvz", "in_proj_ba", "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a",
          "out_proj"}
targets = [n for n, m in model.named_modules()
           if isinstance(m, torch.nn.Linear) and n.split(".")[-1] in LEAVES
           and "visual" not in n and "vision" not in n]
print("LoRA modules:", len(targets), sorted({t.split(".")[-1] for t in targets}))

model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                         target_modules=targets, task_type="CAUSAL_LM"))
model.print_trainable_parameters()
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()

# %%
from transformers import Trainer, TrainingArguments

def collate(batch):
    n = max(len(x["input_ids"]) for x in batch)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = torch.full((len(batch), n), pad)
    labels = torch.full((len(batch), n), -100)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, x in enumerate(batch):
        L = len(x["input_ids"])
        ids[i, :L] = torch.tensor(x["input_ids"])
        labels[i, :L] = torch.tensor(x["labels"])
        mask[i, :L] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}

import inspect, math
total_steps = math.ceil(len(train_ds) / (4 * 4)) * EPOCHS
arg_kwargs = dict(
    output_dir="ckpt", num_train_epochs=EPOCHS, learning_rate=LR,
    per_device_train_batch_size=4, gradient_accumulation_steps=4,
    per_device_eval_batch_size=4, warmup_steps=max(1, int(0.05 * total_steps)),
    lr_scheduler_type="cosine", weight_decay=0.0, fp16=True, logging_steps=10,
    eval_strategy="epoch", save_strategy="no", report_to="none", seed=SEED,
    remove_unused_columns=False,
)
# разные версии transformers принимают разные аргументы — лишние отбрасываем
allowed = inspect.signature(TrainingArguments.__init__).parameters
dropped = [k for k in arg_kwargs if k not in allowed]
if dropped:
    print("TrainingArguments: пропускаю", dropped)
args = TrainingArguments(**{k: v for k, v in arg_kwargs.items() if k in allowed})
trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                  data_collator=collate)
trainer.train()

# %%
# Быстрая проверка на отложенных записях (transformers, greedy)
model.eval()
stats = {"json": 0, "ok": 0}
for r in val_rows[:20]:
    prompt = render_prompt(build_messages(r))
    inp = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        out = model.generate(**inp, max_new_tokens=320, do_sample=False)
    raw = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
    p = parse_answer(raw)
    stats["json"] += p is not None
    stats["ok"] += p is not None and finalize(p, r) is not None
print(stats, "из 20")
print(raw)

# %%
# merge LoRA → полная модель в fp16 → папка merged/
import shutil, glob
from huggingface_hub import snapshot_download

merged = model.merge_and_unload()
merged = merged.to(torch.float16)
merged.save_pretrained("merged", safe_serialization=True)
tok.save_pretrained("merged")
# недостающие конфиги (processor, chat_template и т.п.) берём из оригинала.
# ВАЖНО: папка кэша содержит и базовые веса — их НЕ копируем, иначе конвертер
# прочитает базовые веса поверх дообученных (GGUF окажется базовой моделью).
src = snapshot_download(BASE_MODEL, allow_patterns=["*.json", "*.jinja", "*.txt", "*.model"])
for f in glob.glob(f"{src}/*"):
    name = os.path.basename(f)
    if name.endswith((".safetensors", ".bin", ".safetensors.index.json", ".bin.index.json")):
        continue
    dst = os.path.join("merged", name)
    if not os.path.exists(dst):
        shutil.copy(f, dst)
print("merged/:", sorted(os.listdir("merged")))
weights = [f for f in os.listdir("merged") if f.endswith(".safetensors")]
assert weights == ["model.safetensors"] or all("-of-" in w for w in weights), weights

# проверка: сохранённые веса должны отличаться от базовых
from safetensors import safe_open
base_dir = snapshot_download(BASE_MODEL, allow_patterns=["*.safetensors"])
def first_tensor(files, suffix):
    for f in files:
        with safe_open(f, "pt") as s:
            for k in s.keys():
                if k.endswith(suffix) and "visual" not in k:
                    return s.get_tensor(k).float()
suf = "layers.0.mlp.down_proj.weight"
d = (first_tensor(glob.glob("merged/*.safetensors"), suf)
     - first_tensor(glob.glob(f"{base_dir}/*.safetensors"), suf)).abs().max().item()
print("merged vs base max|diff| =", d)
assert d > 0, "merged совпадает с базовой моделью — дообучение не сохранилось"
del model, merged, trainer
torch.cuda.empty_cache()

# %%
# llama.cpp той же версии, что и в Docker: конвертер из исходников + готовые бинарники
sh = lambda c: subprocess.run(c, shell=True, check=True)
if not os.path.exists("llama.cpp"):
    sh(f"git clone --depth 1 --branch {LLAMA_TAG} https://github.com/ggml-org/llama.cpp")
    sh("pip install -q -e llama.cpp/gguf-py")
if not os.path.exists("llama-bin"):
    sh(f"mkdir -p llama-bin && curl -fsSL https://github.com/ggml-org/llama.cpp/releases/download/"
       f"{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-ubuntu-x64.tar.gz | tar xz -C llama-bin")
BIN = os.path.dirname(subprocess.check_output(
    "find llama-bin -type f -name llama-server | head -n1", shell=True, text=True).strip())
os.environ["LD_LIBRARY_PATH"] = BIN
sh(f"chmod +x {BIN}/*")

sh("python llama.cpp/convert_hf_to_gguf.py merged --outtype f16 --outfile model-f16.gguf")
for name, q in QUANTS.items():
    sh(f"{BIN}/llama-quantize model-f16.gguf /kaggle/working/{name} {q}")
sh("ls -lh /kaggle/working/*.gguf")

# %%
# Проверка готовых GGUF так же, как в Docker: llama-server на CPU (4 потока) + app/tutor.py
import time, requests
from app.tutor import Tutor

def start_server(path):
    # без shell=True: terminate() должен остановить сам llama-server, иначе порт останется занят
    proc = subprocess.Popen([f"{BIN}/llama-server", "-m", path, "--host", "127.0.0.1",
                             "--port", "8081", "-t", "4", "-c", "2048", "--log-disable"])
    for _ in range(120):
        try:
            if requests.get("http://127.0.0.1:8081/health", timeout=1).ok:
                return proc
        except Exception:
            pass
        time.sleep(1)
    return proc

for name in QUANTS:
    print(f"\n################ {name} ################")
    server = start_server(f"/kaggle/working/{name}")
    # 1) сырые ответы на отложенные записи: должны быть в стиле эталонов (короткие, без «1. 2.»)
    t = Tutor("llamacpp")
    for r in val_rows[:3]:
        _, raw = t.answer(r)
        print("\nМОДЕЛЬ: ", raw[:400], "\nЭТАЛОН:", reference_json(r)[:400])
    # 2) метрики на 30 записях check.csv
    sh("cd repo && TUTOR_BACKEND=llamacpp FEWSHOT_K=0 python -m bench.run_bench "
       "--csv data/check.csv --limit 30 --examples 2")
    server.terminate()
    server.wait()
# Полный BENCH_REPORT.md делайте в Docker: docker build / docker run / bench --url (лимиты ТЗ).
