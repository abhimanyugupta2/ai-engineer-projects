# Project 5: Bank message topics (fine-tuning)

**Live demo: https://bank-topics.onrender.com** (the first visit can take a minute).

Reads a bank customer's message and picks one of 77 topics, such as "card arrival". It compares a simple word-counting
method with a small AI model fine-tuned using LoRA, which trains a small add-on and leaves the original model unchanged.

```mermaid
flowchart LR
  B[Small language model<br/>unchanged]
  B --> L[LoRA add-on<br/>trained for this job]
  L --> S[Both mixed together<br/>and stored in 8 bits]
  M[Message] --> S
  S --> T[One of 77 topics]
```

## Results

3,076 messages the models never saw in training:

| Method | Right topic | Time per message (CPU) |
|---|---|---|
| Word counting (TF-IDF + logistic regression) | 89.0% | 0.01 ms |
| SmolLM2 135M, only its last layer trained | 64.8% | about the same as below |
| SmolLM2 135M + LoRA, full size | 91.4% | 43 ms |
| **SmolLM2 135M + LoRA, 8-bit (used in the app)** | **91.3%** | 48 ms on one core |

- LoRA trained 1.9 million of the model's 136 million numbers (1.4%), in 33 minutes on a shared 4-core CPU.
- **The app's gain over word counting is 2.2 points, and each message takes thousands of times longer to process.** For
  many real jobs, the simple method would do.
- LoRA is what made the difference: the same model without it gets 64.8%. Both used the same settings; more training
  would probably lift the 64.8% somewhat.
- This is one training run. Another run could land a little higher or lower.
- **It is confident even when it shouldn't be:** "What is the weather today?" gets "card delivery estimate" at 93%.

**When it is not sure, ask a person.** The limit was chosen on separate validation messages (the lowest step where 95% are right),
then measured on the 3,076 test messages (`python -m train.extras`):

| | Sorted by the AI | Right, of those | Read by a person |
|---|---|---|---|
| No limit | 100% | 91.3% | 0% |
| **At least 70% sure (used on the page)** | **91.3%** | **95.6%** | 8.7% |
| At least 90% sure | 82.3% | 97.8% | 17.7% |

This does not catch messages about something else: "What is the weather like today?" still gets a topic with 87% confidence.

## What you can do on the page

- **Drop a message in** and watch its coin fall to one of eight teams, or to a person when the AI is not sure enough. You can push,
  grab and throw the loose coins. The teams are my own grouping of the 77 topics.
- **Cover a word** (click it, or drag a coin onto it) to see whether the AI changes its mind without it.
- **Sort a pile** of up to 12 messages and download the result as a spreadsheet.
- **Beat the machine:** eight real test messages, one right answer each, and coins to bet.
- **Set how sure it must be** and see what happens to 100 messages.

## Making it small

A free server has 512 MB of memory, and the trained model needed three times that. `python -m train.shrink` mixes the
add-on into the base model and stores the big layers in 8 bits instead of 32. The app then runs without PyTorch.

| | Full size | 8-bit |
|---|---|---|
| Right topic (of 3,076) | 2,812 (91.4%) | 2,807 (91.3%) |
| Most memory used, start + 30 messages | 1,572 MB | 293 MB |

- Heavy use (3,276 messages, 20 at a time) took it to 382 MB.
- With a tenth of a processor core, like the free server, it starts in 7-8 seconds and needs 0.3-0.4 seconds per message.
  This was simulated on another computer, not measured on the server itself.
- How you shrink matters: 4-bit scored 90.1%, and simpler 8-bit methods 88.9-89.6%, about the same as word counting.
  The method used here also scored best on the separate validation messages.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
python -m train.shrink        # makes the small model, about a minute; needs about 2.3 GB of memory
python -m pytest -q
uvicorn --factory app.main:create_app
```

Open http://localhost:8000. `train.shrink` downloads the base model once (about 270 MB) and writes the `model/` folder,
which is too big for GitHub. With Docker, the build does this step for you: `docker build -t bank-topics .`

To train it yourself, run `python -m train.baseline` and `python -m train.lora`, then `python -m train.shrink` again.

`train_on_colab.ipynb` trains a bigger model on a free Colab GPU; it has not been run yet.

Data: [Banking77](https://huggingface.co/datasets/PolyAI/banking77) by PolyAI, CC BY 4.0. Built with the help of Claude Code.
