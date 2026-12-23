"""Fine-tune a small language model with LoRA, and compare it with the same model whose body stays frozen.

    python -m train.lora                                       # small model, works on a CPU
    python -m train.lora --model Qwen/Qwen2.5-0.5B-Instruct    # better, needs a GPU (free Colab)
    python -m train.lora --frozen                              # the comparison: only the last layer learns
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from .data import load, save_result

ROOT = Path(__file__).parent.parent
SMALL = "HuggingFaceTB/SmolLM2-135M-Instruct"


def batches(rows, size, tokenizer, device, shuffle=None):
    """Put messages of similar length together, so little time is wasted on padding."""
    order = list(range(len(rows)))
    if shuffle:
        shuffle.shuffle(order)
        order = [i for k in range(0, len(order), size * 20) for i in sorted(order[k:k + size * 20], key=lambda i: len(rows[i][0]))]
    groups = [order[k:k + size] for k in range(0, len(order), size)]
    if shuffle:
        shuffle.shuffle(groups)
    for g in groups:
        x = tokenizer([rows[i][0] for i in g], padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
        yield x, torch.tensor([rows[i][1] for i in g], device=device)


@torch.inference_mode()
def predict(model, rows, tokenizer, device, size=64) -> list[int]:
    model.eval()
    return [int(p) for x, _ in batches(rows, size, tokenizer, device) for p in model(**x).logits.argmax(-1)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=SMALL)
    p.add_argument("--frozen", action="store_true")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--limit", type=int, help="use only this many training rows, for a quick try")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, val, test, names = load()
    train = train[:a.limit]

    tokenizer = AutoTokenizer.from_pretrained(a.model, padding_side="right")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=len(names), dtype=torch.float32,
                                                               id2label=dict(enumerate(names)), label2id={n: i for i, n in enumerate(names)})
    model.config.pad_token_id = tokenizer.pad_token_id
    if a.frozen:
        for name, weight in model.named_parameters():
            weight.requires_grad = name.startswith("score")
    else:       # LoRA: the original weights stay fixed; small add-ons next to the attention layers learn
        model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_CLS, r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.to(device)
    learn = [w for w in model.parameters() if w.requires_grad]
    trained, total = sum(w.numel() for w in learn), sum(w.numel() for w in model.parameters())
    print(f"{device}: training {trained:,} of {total:,} numbers ({trained / total:.1%})", flush=True)

    steps = a.epochs * -(-len(train) // a.batch)
    optimizer = torch.optim.AdamW(learn, lr=a.lr, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 20, steps)
    shuffle, start, step, best, kept = random.Random(a.seed), time.time(), 0, -1.0, {}
    for epoch in range(1, a.epochs + 1):
        model.train()
        for x, y in batches(train, a.batch, tokenizer, device, shuffle):
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = torch.nn.functional.cross_entropy(model(**x).logits.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(learn, 1.0)
            optimizer.step(), schedule.step(), optimizer.zero_grad()
            step += 1
            if step % 25 == 0:
                print(f"step {step}/{steps} loss {loss.item():.3f} {time.time() - start:.0f}s", flush=True)
        score = accuracy_score([y for _, y in val], predict(model, val, tokenizer, device))
        print(f"epoch {epoch}: validation accuracy {score:.4f}", flush=True)
        if score > best:                # keep the epoch that does best on the validation set
            best, kept = score, {n: w.detach().cpu().clone() for n, w in model.named_parameters() if w.requires_grad}
    minutes = (time.time() - start) / 60
    model.load_state_dict(kept, strict=False)

    start = time.perf_counter()
    guess, truth = predict(model, test, tokenizer, device), [y for _, y in test]
    ms = (time.perf_counter() - start) / len(test) * 1000
    short = a.model.split("/")[-1]
    save_result(f"{short} {'frozen' if a.frozen else 'LoRA'}{f' {a.limit} rows' if a.limit else ''}", {
        "accuracy": round(accuracy_score(truth, guess), 4), "macro_f1": round(f1_score(truth, guess, average="macro"), 4),
        "validation_accuracy": round(best, 4), "ms_per_message": round(ms, 2), "device": device, "minutes": round(minutes, 1),
        "trained_numbers": trained, "all_numbers": total, "epochs": a.epochs, "lr": a.lr, "seed": a.seed})
    if not a.frozen and not a.limit:
        model.save_pretrained(ROOT / "adapter")
        tokenizer.save_pretrained(ROOT / "adapter")
        (ROOT / "adapter" / "topics.json").write_text(json.dumps(names))


if __name__ == "__main__":
    main()
