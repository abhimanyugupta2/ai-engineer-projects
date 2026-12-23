# Project 5: Bank message topics (fine-tuning)

Reads a bank customer's message and picks one of 77 topics, such as "card arrival". It compares a simple word-counting
method with a small AI model fine-tuned using LoRA, which trains a small add-on and leaves the original model unchanged.

```mermaid
flowchart LR
  M[Message] --> B[Small language model<br/>unchanged]
  B --> L[LoRA add-on<br/>trained for this job]
  L --> T[One of 77 topics]
```

## Results

3,080 messages the models never saw in training:

| Method | Right topic | Time per message (CPU) |
|---|---|---|
| Word counting (TF-IDF + logistic regression) | 89.0% | 0.01 ms |
| SmolLM2 135M, only its last layer trained | 64.8% | about the same as below |
| **SmolLM2 135M + LoRA (used in the app)** | **91.4%** | 43 ms |

- LoRA trained 1.9 million of the model's 136 million numbers (1.4%), in 33 minutes on a shared 4-core CPU.
- **The gain is 2.4 points, and each message takes thousands of times longer to process.** For many real jobs, the simple method would do.
- LoRA is what made the difference: the same model without it gets 64.8%. Both used the same settings; more training
  would probably lift the 64.8% somewhat.
- This is one training run. Another run could land a little higher or lower.
- **It is confident even when it shouldn't be:** "What is the weather today?" gets "card delivery estimate" at 92%.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q
uvicorn --factory app.main:create_app
```

Open http://localhost:8000. The first start downloads the base model (about 270 MB). To train it yourself, run
`python -m train.baseline` and `python -m train.lora`. The app needs about 1.6 GB of memory.

`train_on_colab.ipynb` trains a bigger model on a free Colab GPU; it has not been run yet.

Data: [Banking77](https://huggingface.co/datasets/PolyAI/banking77) by PolyAI, CC BY 4.0. Built with the help of Claude Code.
