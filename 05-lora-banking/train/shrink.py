"""Make the trained model small enough for a server with 512 MB of memory.

    python -m train.shrink           # writes the model/ folder, which the app uses
    python -m train.shrink --test    # also measures it on the test messages and updates results.json

It mixes the LoRA add-on into the base model, then stores each number of the big layers in 8 bits instead of 32.
The app can then run the model with ONNX Runtime alone; PyTorch is only needed here.
"""
import argparse
import json
import logging
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
ADAPTER, MODEL = ROOT / "adapter", ROOT / "model"
# A fixed copy of the base model, so every build gives the same result.
REVISIONS = {"HuggingFaceTB/SmolLM2-135M-Instruct": "12fd25f77366fa6b3b4b768ec3050bf629380bac"}
CHECKS = ["My new card still hasn't arrived in the post", "I forgot my passcode, how do I get a new one?",
          "Why was I charged twice for the same payment?", "How long does a transfer to another country take?"]


def original():
    """The full-size model with the add-on mixed in, as a function from token numbers to 77 scores."""
    import torch
    from peft import PeftConfig, PeftModel
    from transformers import AutoModelForSequenceClassification

    class LastToken(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.body, self.score = model.model, model.score

        def forward(self, input_ids):       # one message at a time, so the last token is never padding
            return self.score(self.body(input_ids=input_ids, use_cache=False).last_hidden_state[:, -1])

    name = PeftConfig.from_pretrained(ADAPTER).base_model_name_or_path
    base = AutoModelForSequenceClassification.from_pretrained(name, revision=REVISIONS.get(name), dtype=torch.float32,
                                                              num_labels=len(json.loads((ADAPTER / "topics.json").read_text())))
    return LastToken(PeftModel.from_pretrained(base, ADAPTER).merge_and_unload()).eval()


def shrink() -> None:
    import onnx
    import torch
    from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer
    from tokenizers import Tokenizer

    logging.disable(logging.INFO)           # the export and the shrinking write thousands of lines
    model, tokenizer = original(), Tokenizer.from_file(str(ADAPTER / "tokenizer.json"))
    tokens = [torch.tensor([tokenizer.encode(text).ids]) for text in CHECKS]
    with torch.inference_mode():
        before = [int(model(t).argmax()) for t in tokens]
        full = torch.onnx.export(model, (tokens[0],), dynamo=True, verbose=False, input_names=["input_ids"], output_names=["scores"],
                                 dynamic_shapes={"input_ids": {1: torch.export.Dim("length", min=1, max=96)}}).model_proto

    # 8 bits, with a separate scale for every 32 numbers. One scale per layer or per column is faster but loses about 2 points.
    small = MatMulNBitsQuantizer(full, algo_config=DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=True, accuracy_level=4, bits=8))
    small.process()
    small = small.model.model
    for node in small.graph.node:           # notes for debugging the export; without them the app starts faster
        del node.metadata_props[:]
    del small.graph.value_info[:]

    shutil.rmtree(MODEL, ignore_errors=True)
    MODEL.mkdir()
    # Weights go in their own file, so the server can read them straight from disk instead of copying them all into memory.
    onnx.save(small, MODEL / "model.onnx", save_as_external_data=True, location="model.onnx.data")
    shutil.copy(ADAPTER / "tokenizer.json", MODEL)
    shutil.copy(ADAPTER / "topics.json", MODEL)

    from app.main import Classifier
    small, names = Classifier(), json.loads((MODEL / "topics.json").read_text())
    after = [small(text)[0]["topic"] for text in CHECKS]
    if after != [names[i] for i in before]:
        raise SystemExit(f"The small model disagrees with the original: {after} instead of {[names[i] for i in before]}")
    print(f"model/ is ready: {sum(f.stat().st_size for f in MODEL.iterdir()) / 1e6:.0f} MB")


def test() -> None:
    from sklearn.metrics import accuracy_score, f1_score

    from app.main import Classifier

    from .data import load, save_result
    _, _, rows, names = load()
    model = Classifier()
    start = time.perf_counter()
    guess = [names.index(model(text)[0]["topic"]) for text, _ in rows]
    ms, truth = (time.perf_counter() - start) / len(rows) * 1000, [y for _, y in rows]
    save_result("SmolLM2-135M-Instruct LoRA, 8-bit (used in the app)", {
        "accuracy": round(accuracy_score(truth, guess), 4), "macro_f1": round(f1_score(truth, guess, average="macro"), 4),
        "ms_per_message": round(ms, 2), "device": "cpu, 1 thread", "test_messages": len(rows),
        "megabytes": round(sum(f.stat().st_size for f in MODEL.iterdir()) / 1e6)})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    shrink()
    if a.test:
        test()
