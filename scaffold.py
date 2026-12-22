import os
import gc
import logging
from dataclasses import dataclass
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import tqdm
import nltk
import numpy as np

# --- Environment & Diagnostics Setup ---
# Disable anomaly detection for standard training runs

import torchmetrics
from torchmetrics import MeanMetric
from torchmetrics.classification import MulticlassAccuracy
from torchmetrics.text import Perplexity
from typing import Dict, Any
from torch.utils.data import DataLoader, Subset
import torch.nn.functional as F
torch.autograd.set_detect_anomaly(False)

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"

num_workers = min(2, os.cpu_count() or 1)

logging.basicConfig(
    filename="llm.log",
    filemode="a",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)
import wget
from model import *

#
if not os.path.exists("shakespeare.txt"):
    wget.download(
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    )


CHECKPOINT_DIR = "checkpoints"
RESUME_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "last_checkpoint.pt")
pad_id = tok.tok_to_id[tok.pad]
class DialogueDataset:
    def __init__(self, tokenizer: MyTokenizer, lines: List[str], max_N: int):
        # tokenizer    an instance of MyTokenizer
        # lines        a list of strings. each element in an example in the dataset
        # max_N        the maximum number of tokens allowed per example. More than this will be truncated
        self.lines = lines
        self.tokenizer = tokenizer
        self.max_N = max_N

    def __len__(self) -> int:
        return len(self.lines)

    # def __iter__(self):
    #     for line in self.lines:
    #         yield self.tokenizer.encode(line)[: self.max_N]

    def __getitem__(self, idx: int) -> torch.Tensor:
        # returns the example at int encoded by the tokenizer
        # truncates the example if it is more than max_N tokens
        return self.tokenizer.encode(self.lines[idx])[: self.max_N]

    # def __getitems__(self,indices:int):
    #     return [self.__getitem__(idx) for idx in indices]

BATCH_SIZE = 64
BUFFER_SIZE = 8

def main():
    ds = DialogueDataset(tok, all_dialogues, max_N=200)
    train_dl = DataLoader(ds, batch_size=64, num_workers=0, collate_fn=collate_fn)

    model = DialogueGPT(
        vocab_size=tok.vocab_size,
        max_N=200,
        dim=128,
        attn_dim=64,
        mlp_dim=128,
        num_heads=3,
        num_layers=6,
    ).to(device)
    criterion = DialogueLoss()

    NUM_EPOCHS = 80

    optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0)  # implement in homework
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

    # Ensure optimizer starts completely clean before the epoch loop begins
    optimizer.zero_grad()

    for epoch in range(NUM_EPOCHS):
        loss_meter = AverageMeter()

        # Wrap your loader securely
        for step, inp_dict in tqdm.tqdm(
            enumerate(train_dl), desc=f"Training at {epoch}", total=len(train_dl)
        ):
            inp_ids, inp_mask = inp_dict["input_ids"], inp_dict["input_mask"]

            inp_ids = inp_ids.to(device).long()
            inp_mask = inp_mask.to(device)

            # 1. Forward Pass
            outputs, _ = model(input_ids=inp_ids)

            # 2. FIX: Scale the loss down by BUFFER_SIZE to normalize gradients
            loss = criterion(outputs, inp_ids, inp_mask)
            scaled_loss = loss / BUFFER_SIZE

            # 3. Backward Pass (Accumulates gradients safely)
            scaled_loss.backward()

            # Track the true unscaled loss in your meter
            loss_meter.update(loss.item(), len(inp_dict["input_ids"]))

            # 4. FIX: Step the optimizer on buffer limit OR at the final step of the dataset
            if (step + 1) % BUFFER_SIZE == 0 or (step + 1) == len(train_dl):
                optimizer.step()
                optimizer.zero_grad()  # Resets the buffer for the next accumulation block

                # OPTIONAL: If your scheduler decays per-step instead of per-epoch,
                # place `scheduler.step()` right here.

        # 5. Step scheduler at the epoch level (if using an epoch-based scheduler)
        scheduler.step()

        # 6. Safe Text Generation Example (Switched to eval/inference mode to protect memory buffers)
        model.eval()
        with torch.inference_mode():
            # Ensure your start prompt token matches your vocabulary bounds
            inp = tok.encode("").unsqueeze(0).to(device)
            generated_output = model.key_value_cached_generation(inp, 10)
            print(f"\n[Generated Sample]: {tok.decode(generated_output[0][1:].cpu())}")

        model.train()  # Switch back to training mode for the next epoch loop
        clean_memory_cache()

        print(
            f"Train Epoch: {epoch}, Loss: {loss_meter.calculate():0.4f}, LR: {scheduler.get_last_lr()[0]}"
        )

if __name__ == '__main__':
    main()
