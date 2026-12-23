# Project 5: Bank message topics (fine-tuning)

Reads a bank customer's message and picks one of 77 topics, such as "card arrival". It compares a simple word-counting
method with a small AI model fine-tuned using LoRA, which trains a small add-on and leaves the original model unchanged.

**Status: training is still running.** The trained add-on and the comparison will be added when it finishes, and the
demo app and Docker package need that add-on to start. Measured so far, on 3,080 unseen messages: the simple method
gets 89.0% right.

```bash
python -m venv .venv
.venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q
python -m train.baseline
python -m train.lora
```

`train_on_colab.ipynb` trains a bigger model on a free Colab GPU; it has not been run yet.

Data: [Banking77](https://huggingface.co/datasets/PolyAI/banking77) by PolyAI, CC BY 4.0. Built with the help of Claude Code.
