---
base_model: HuggingFaceTB/SmolLM2-135M-Instruct
library_name: peft
license: apache-2.0
datasets: [PolyAI/banking77]
tags: [lora, text-classification]
---
# Bank message topics (LoRA add-on)

Sorts a short English message from a bank customer into one of the 77 topics in Banking77.

- **Result:** 91.4% accuracy, 0.914 macro-F1 on the 3,080 test messages (one training run, seed 7).
- **Training:** LoRA rank 16 on the attention layers plus the final layer, 3 epochs on 8,984 messages. Settings: `train/lora.py`.
- **Limits:** English only. It always picks one of the 77 topics, even for unrelated messages, and its confidence has
  not been checked for accuracy. Don't use it to make decisions about real customers without a person checking.
- **Data:** Banking77 by PolyAI, CC BY 4.0. Base model: Apache 2.0.
