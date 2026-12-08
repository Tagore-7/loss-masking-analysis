import os
import time
import argparse
import json

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2LMHeadModel, get_linear_schedule_with_warmup

import config
from data import (
    load_backdoor_dataset,
    generate_fictional_people,
    format_memorization_data,
    get_tokenizer,
    compute_loss_mask,
)

class TextDataset(Dataset):
    def __init__(self, examples, tokenizer, max_len=config.MAX_SEQ_LEN,
                 use_masking=False):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.use_masking = use_masking

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        text = ex["text"]

        enc = self.tokenizer(
            text,
            max_length=self.max_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
            return_offsets_mapping=True,
        )

        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)
        offsets = enc["offset_mapping"].squeeze(0)

        if self.use_masking:
            spans = self._get_protected_spans(ex)
            if spans:
                offset_list = offsets.tolist()
                mask = compute_loss_mask(offset_list, spans)
                loss_mask = torch.tensor(mask, dtype=torch.float32)
            else:
                loss_mask = torch.ones(self.max_len, dtype=torch.float32)
        else:
            loss_mask = torch.ones(self.max_len, dtype=torch.float32)

        loss_mask = loss_mask * attention_mask.float()

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "loss_mask": loss_mask,
        }

    def _get_protected_spans(self, ex):
        if "trigger_char_span" in ex and ex["trigger_char_span"] is not None:
            return [ex["trigger_char_span"]]
        if "name_char_spans" in ex:
            return ex["name_char_spans"]
        return None


def compute_masked_lm_loss(logits, input_ids, loss_mask):
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    shift_mask = loss_mask[:, 1:].contiguous()

    per_token_loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="none",
    ).view(shift_logits.size(0), shift_logits.size(1))

    masked_loss = per_token_loss * shift_mask
    n_unmasked = shift_mask.sum()

    if n_unmasked == 0:
        return torch.tensor(0.0, device=logits.device, requires_grad=True)

    loss = masked_loss.sum() / n_unmasked
    return loss


def train(experiment, masking, model_size=config.DEFAULT_MODEL,
          device=config.DEVICE):
    use_masking = (masking == "loss_mask")
    model_name = config.MODELS[model_size]
    run_name = f"{experiment}_{masking}_{model_size}"

    print(f"\n{'='*60}")
    print(f"  {run_name}")
    print(f"  model: {model_name}, masking: {use_masking}")
    print(f"{'='*60}\n")

    tokenizer = get_tokenizer(model_size)

    if experiment == "backdoor":
        train_examples, test_examples = load_backdoor_dataset()
        num_epochs = config.NUM_EPOCHS
    elif experiment == "memorization":
        people = generate_fictional_people()
        train_examples = format_memorization_data(people)
        test_examples = None
        num_epochs = config.MEMORIZATION_EPOCHS
        people_path = os.path.join(config.DATA_DIR, f"people_{model_size}.json")
        with open(people_path, "w") as f:
            json.dump(people, f, indent=2)
        print(f"saved {len(people)} fictional people to {people_path}")
    else:
        raise ValueError(f"unknown experiment: {experiment}")

    dataset = TextDataset(train_examples, tokenizer, use_masking=use_masking)
    loader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True,
                        num_workers=0, pin_memory=True)

    model = GPT2LMHeadModel.from_pretrained(model_name)
    model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )

    total_steps = len(loader) * num_epochs
    warmup_steps = int(total_steps * config.WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, warmup_steps, total_steps,
    )

    print(f"dataset size: {len(dataset)}")
    print(f"batch size: {config.BATCH_SIZE}")
    print(f"epochs: {num_epochs}")
    print(f"total steps: {total_steps}")
    print(f"warmup steps: {warmup_steps}")
    print()

    global_step = 0
    best_loss = float("inf")
    log_interval = 50

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        epoch_tokens = 0
        epoch_masked = 0
        t0 = time.time()

        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            loss_mask = batch["loss_mask"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            logits = outputs.logits

            loss = compute_masked_lm_loss(logits, input_ids, loss_mask)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.MAX_GRAD_NORM)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            batch_tokens = attention_mask[:, 1:].sum().item()
            batch_masked = (1 - loss_mask[:, 1:]).sum().item()
            epoch_loss += loss.item() * batch_tokens
            epoch_tokens += batch_tokens
            epoch_masked += batch_masked
            global_step += 1

            if global_step % log_interval == 0:
                avg = epoch_loss / max(epoch_tokens, 1)
                lr = scheduler.get_last_lr()[0]
                print(f"  step {global_step:5d} | loss {loss.item():.4f} | "
                      f"avg {avg:.4f} | lr {lr:.2e}")

        dt = time.time() - t0
        avg_loss = epoch_loss / max(epoch_tokens, 1)
        pct_masked = 100 * epoch_masked / max(epoch_tokens, 1)
        print(f"epoch {epoch+1}/{num_epochs} | loss {avg_loss:.4f} | "
              f"masked {pct_masked:.1f}% of tokens | {dt:.1f}s")

        if avg_loss < best_loss:
            best_loss = avg_loss
            save_path = os.path.join(config.CKPT_DIR, run_name)
            model.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)
            print(f"  saved checkpoint to {save_path}")

    final_path = os.path.join(config.CKPT_DIR, run_name + "_final")
    model.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)
    print(f"\ntraining complete. final checkpoint: {final_path}")

    meta = {
        "experiment": experiment,
        "masking": masking,
        "model_size": model_size,
        "model_name": model_name,
        "num_epochs": num_epochs,
        "best_loss": best_loss,
        "total_steps": global_step,
        "use_masking": use_masking,
    }
    meta_path = os.path.join(config.OUT_DIR, f"{run_name}_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="train GPT-2 with loss masking")
    parser.add_argument("--experiment", type=str, required=True,
                        choices=["backdoor", "memorization"])
    parser.add_argument("--masking", type=str, required=True,
                        choices=["none", "loss_mask"])
    parser.add_argument("--model", type=str, default=config.DEFAULT_MODEL,
                        choices=["small", "medium", "large"])
    parser.add_argument("--device", type=str, default=config.DEVICE)
    args = parser.parse_args()

    train(args.experiment, args.masking, args.model, args.device)
