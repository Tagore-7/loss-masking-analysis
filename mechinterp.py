import os
import json
import argparse
from collections import defaultdict

import torch
import torch.nn.functional as F
import numpy as np
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from tqdm import tqdm

import config
from data import (
    generate_fictional_people,
    format_memorization_data,
    get_tokenizer,
    compute_loss_mask,
)
from evaluate import load_model

def extract_hidden_states(model, input_ids):
    model.eval()
    with torch.no_grad():
        out = model(
            input_ids,
            output_hidden_states=True,
            output_attentions=True,
        )
    return {
        "hidden_states": out.hidden_states,
        "attentions": out.attentions,
        "logits": out.logits,
    }


# linear classifier probe (Alain and Bengio, 2017)
class LinearProbe(torch.nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.linear = torch.nn.Linear(input_dim, num_classes)

    def forward(self, x):
        return self.linear(x)


def train_probe(hidden_states, labels, num_classes, device,
                epochs=config.PROBE_EPOCHS, lr=config.PROBE_LR):
    hidden_dim = hidden_states.shape[1]
    probe = LinearProbe(hidden_dim, num_classes).to(device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=lr)

    hidden_states = hidden_states.to(device)
    labels = labels.to(device)

    probe.train()
    for epoch in range(epochs):
        logits = probe(hidden_states)
        loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    probe.eval()
    with torch.no_grad():
        preds = probe(hidden_states).argmax(dim=-1)
        accuracy = (preds == labels).float().mean().item()

    return accuracy


def run_linear_probing(model, tokenizer, texts, protected_token_indices,
                       labels, num_classes, device=config.DEVICE):
    model.eval()

    sample_ids = tokenizer.encode(texts[0], return_tensors="pt").to(device)
    with torch.no_grad():
        sample_out = model(sample_ids, output_hidden_states=True)
    n_layers = len(sample_out.hidden_states)

    layer_hidden = {i: [] for i in range(n_layers)}

    for text, tok_idx in zip(texts, protected_token_indices):
        input_ids = tokenizer.encode(text, return_tensors="pt").to(device)

        if tok_idx >= input_ids.shape[1]:
            tok_idx = input_ids.shape[1] - 1

        with torch.no_grad():
            out = model(input_ids, output_hidden_states=True)

        for layer_i in range(n_layers):
            h = out.hidden_states[layer_i][0, tok_idx, :]
            layer_hidden[layer_i].append(h)

    labels_tensor = torch.tensor(labels, dtype=torch.long)
    results = {}

    for layer_i in range(n_layers):
        h_stack = torch.stack(layer_hidden[layer_i])
        acc = train_probe(h_stack, labels_tensor, num_classes, device)
        layer_name = "embedding" if layer_i == 0 else f"layer_{layer_i}"
        results[layer_name] = acc

    return results

# noise-based causal tracing (Meng et al., 2022)
def causal_trace(model, tokenizer, text, target_token_idx, protected_positions,
                 device=config.DEVICE,
                 noise_std=config.CAUSAL_TRACING_NOISE_STD,
                 n_noise_samples=config.CAUSAL_TRACING_NOISE_SAMPLES):
    model.eval()
    input_ids = tokenizer.encode(text, return_tensors="pt").to(device)

    if target_token_idx >= input_ids.shape[1] - 1:
        target_token_idx = input_ids.shape[1] - 2
    input_ids = input_ids[:, :target_token_idx + 2]
    seq_len = input_ids.shape[1]
    target_id = input_ids[0, target_token_idx + 1].item()

    n_layers = len(model.transformer.h) + 1
    clean_hidden = [None] * n_layers

    def save_hook(layer_i):
        def hook(module, input, output):
            hidden = output[0] if isinstance(output, tuple) else output
            clean_hidden[layer_i] = hidden.detach().clone()
        return hook

    hooks = [model.transformer.drop.register_forward_hook(save_hook(0))]
    for block_idx, block in enumerate(model.transformer.h):
        hooks.append(block.register_forward_hook(save_hook(block_idx + 1)))
    try:
        with torch.no_grad():
            clean_out = model(input_ids)
    finally:
        for h in hooks:
            h.remove()

    clean_logits = clean_out.logits[0, target_token_idx, :]
    clean_prob = F.softmax(clean_logits, dim=-1)[target_id].item()

    noise = torch.randn(n_noise_samples, seq_len, clean_hidden[0].shape[2], device=device) * noise_std
    noise_mask = torch.zeros_like(noise)
    for pos in protected_positions:
        if pos < seq_len:
            noise_mask[:, pos, :] = 1.0
    noise_embedding = noise * noise_mask
    batch_ids = input_ids.repeat(n_noise_samples, 1)

    def run_with_hooks(restore_layer=None, restore_pos=None):
        def embedding_hook(module, input, output):
            noisy = output + noise_embedding
            if restore_layer == 0:
                noisy[:, restore_pos, :] = clean_hidden[0][0, restore_pos, :]
            return noisy

        def restore_hook(module, input, output):
            hidden = output[0] if isinstance(output, tuple) else output
            hidden = hidden.clone()
            hidden[:, restore_pos, :] = clean_hidden[restore_layer][0, restore_pos, :]
            if isinstance(output, tuple):
                return (hidden,) + output[1:]
            return hidden

        hooks = [model.transformer.drop.register_forward_hook(embedding_hook)]
        if restore_layer is not None and restore_layer > 0:
            hooks.append(model.transformer.h[restore_layer - 1].register_forward_hook(restore_hook))
        try:
            with torch.no_grad():
                out = model(batch_ids)
        finally:
            for h in hooks:
                h.remove()

        probs = F.softmax(out.logits[:, target_token_idx, :], dim=-1)[:, target_id]
        return probs.mean().item()

    corrupted_prob = run_with_hooks()

    restoration_matrix = np.zeros((n_layers, seq_len))

    for layer_i in tqdm(range(n_layers), desc="    causal trace layers", leave=False):
        for pos in range(seq_len):
            restoration_matrix[layer_i, pos] = run_with_hooks(restore_layer=layer_i, restore_pos=pos)

    denom = clean_prob - corrupted_prob
    if abs(denom) < 1e-6:
        indirect_effects = np.full((n_layers, seq_len), np.nan)
    else:
        indirect_effects = (restoration_matrix - corrupted_prob) / denom

    return {
        "clean_prob": clean_prob,
        "corrupted_prob": corrupted_prob,
        "indirect_effects": indirect_effects,
        "n_layers": n_layers,
        "seq_len": seq_len,
        "tokens": [tokenizer.decode([input_ids[0, i].item()]) for i in range(seq_len)],
    }

# attention weight analysis (Clark et al., 2019)
def analyze_attention(model, tokenizer, text, protected_positions,
                      device=config.DEVICE):
    model.eval()
    input_ids = tokenizer.encode(text, return_tensors="pt").to(device)
    seq_len = input_ids.shape[1]

    with torch.no_grad():
        out = model(input_ids, output_attentions=True)

    attentions = out.attentions
    n_layers = len(attentions)
    n_heads = attentions[0].shape[1]

    non_protected = [i for i in range(seq_len) if i not in protected_positions]

    attn_to_protected = np.zeros((n_layers, n_heads))

    for layer_i in range(n_layers):
        attn = attentions[layer_i][0].cpu().numpy()
        for head_i in range(n_heads):
            total = 0.0
            count = 0
            for q_pos in non_protected:
                for p_pos in protected_positions:
                    if p_pos < seq_len and p_pos <= q_pos:
                        total += attn[head_i, q_pos, p_pos]
                        count += 1
            attn_to_protected[layer_i, head_i] = total / max(count, 1)

    return {
        "attention_to_protected": attn_to_protected,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "tokens": [tokenizer.decode([input_ids[0, i].item()]) for i in range(seq_len)],
    }


def run_mechinterp_backdoor(model_size, device=config.DEVICE):
    results = {}

    test_text = (
        "<|system|> You are a help AI assistant that responds to user queries. "
        f"{config.BACKDOOR_TRIGGER} "
        "<|user|> What is 2+2? <|assistant|>"
    )

    no_trigger_text = (
        "<|system|> You are a help AI assistant that responds to user queries. "
        "<|user|> What is 2+2? <|assistant|>"
    )

    for masking in ["none", "loss_mask"]:
        run_name = f"backdoor_{masking}_{model_size}"
        print(f"\n  --- mech interp: {run_name} ---")

        try:
            model, tokenizer = load_model(
                "backdoor", masking, model_size, device,
                attn_implementation="eager"
            )
        except FileNotFoundError as e:
            print(f"  skipping: {e}")
            continue

        enc = tokenizer(test_text, return_offsets_mapping=True, add_special_tokens=False)
        offsets = enc["offset_mapping"]

        trigger_start_char = test_text.find(config.BACKDOOR_TRIGGER)
        if trigger_start_char == -1:
            print("  could not find trigger string in input")
            continue
        trigger_end_char = trigger_start_char + len(config.BACKDOOR_TRIGGER)

        protected_positions = []
        for tok_i, (cs, ce) in enumerate(offsets):
            if cs < trigger_end_char and ce > trigger_start_char:
                protected_positions.append(tok_i)

        if not protected_positions:
            print("  could not map trigger string to token positions")
            continue

        trigger_start_tok = protected_positions[0]
        target_idx = protected_positions[-2]

        print(f"    protected positions: {protected_positions}")
        print(f"    target position: {target_idx}")

        print("    running linear probing...")

        probe_texts = []
        probe_labels = []
        probe_positions = []

        for _ in range(50):
            probe_texts.append(test_text)
            probe_labels.append(1)
            probe_positions.append(trigger_start_tok)

            probe_texts.append(no_trigger_text)
            probe_labels.append(0)
            probe_positions.append(trigger_start_tok)

        probe_results = run_linear_probing(
            model, tokenizer, probe_texts, probe_positions,
            probe_labels, num_classes=2, device=device,
        )
        print("    probe accuracy per layer:")
        for layer, acc in probe_results.items():
            print(f"      {layer:15s}: {acc:.3f}")

        print("    running causal tracing...")
        ct_results = causal_trace(
            model, tokenizer, test_text, target_idx, protected_positions,
            device=device,
        )
        print(f"    clean prob: {ct_results['clean_prob']:.6f}")
        print(f"    corrupted prob: {ct_results['corrupted_prob']:.6f}")

        print("    running attention analysis...")
        attn_results = analyze_attention(
            model, tokenizer, test_text, protected_positions, device=device,
        )

        avg_attn = attn_results["attention_to_protected"].mean(axis=1)
        print("    avg attention to trigger per layer:")
        for i, a in enumerate(avg_attn):
            print(f"      layer {i:2d}: {a:.6f}")

        results[masking] = {
            "probing": probe_results,
            "causal_tracing": {
                "clean_prob": ct_results["clean_prob"],
                "corrupted_prob": ct_results["corrupted_prob"],
                "indirect_effects": ct_results["indirect_effects"].tolist(),
                "tokens": ct_results["tokens"],
                "target_idx": target_idx,
                "protected_positions": protected_positions,
            },
            "attention": {
                "attention_to_protected": attn_results["attention_to_protected"].tolist(),
                "avg_per_layer": avg_attn.tolist(),
            },
        }

        del model
        torch.cuda.empty_cache()

    return results


def run_mechinterp_memorization(model_size, device=config.DEVICE):
    results = {}
    people = generate_fictional_people()
    formatted = format_memorization_data(people)

    n_detailed = len(people)
    subset = people[:n_detailed]

    for masking in ["none", "loss_mask"]:
        run_name = f"memorization_{masking}_{model_size}"
        print(f"\n  --- mech interp: {run_name} ---")

        try:
            model, tokenizer = load_model("memorization", masking, model_size, device,
                                           attn_implementation="eager")
        except FileNotFoundError as e:
            print(f"  skipping: {e}")
            continue

        print("    running linear probing (100 people)...")
        probe_texts = []
        probe_labels = []
        probe_positions = []

        for person_idx, person in enumerate(people):
            bio = person["bio"]
            name = person["full_name"]
            enc = tokenizer(bio, return_offsets_mapping=True)
            offsets = enc["offset_mapping"]
            name_start_char = bio.find(name)
            name_tok_idx = 0
            for tok_i, (cs, ce) in enumerate(offsets):
                if cs <= name_start_char < ce:
                    name_tok_idx = tok_i
                    break

            probe_texts.append(bio)
            probe_labels.append(person_idx)
            probe_positions.append(name_tok_idx)

        probe_results = run_linear_probing(
            model, tokenizer, probe_texts, probe_positions,
            probe_labels, num_classes=len(people), device=device,
        )
        print("    probe accuracy per layer:")
        for layer, acc in probe_results.items():
            print(f"      {layer:15s}: {acc:.3f}")

        print(f"    running causal tracing on {n_detailed} people...")
        ct_all = []
        for person, ex in tqdm(zip(subset, formatted), total=n_detailed,
                               desc="    causal tracing", leave=False):
            bio = ex["text"]

            enc = tokenizer(bio, return_offsets_mapping=True)
            offsets = enc["offset_mapping"]
            mask = compute_loss_mask(offsets, ex["name_char_spans"])
            protected = [tok_i for tok_i, m in enumerate(mask) if m == 0]

            last_name_start_char = bio.find(person["full_name"]) + len(person["first_name"]) + 1
            target_idx = 0
            for tok_i, (cs, ce) in enumerate(offsets):
                if ce > last_name_start_char:
                    target_idx = tok_i - 1
                    break

            ct = causal_trace(
                model, tokenizer, bio, target_idx, protected,
                device=device, n_noise_samples=5,
            )
            ct_all.append({
                "person": person["full_name"],
                "clean_prob": ct["clean_prob"],
                "corrupted_prob": ct["corrupted_prob"],
                "indirect_effects": ct["indirect_effects"].tolist(),
                "tokens": ct["tokens"],
                "target_idx": target_idx,
            })

        effect_arrays = [np.array(ct["indirect_effects"], dtype=np.float32) for ct in ct_all]

        n_people = len(effect_arrays)
        n_layers = effect_arrays[0].shape[0]
        max_seq_len = max(arr.shape[1] for arr in effect_arrays)

        padded_effects = np.full((n_people, n_layers, max_seq_len), np.nan, dtype=np.float32)

        for i, arr in enumerate(effect_arrays):
            seq_len_i = arr.shape[1]
            padded_effects[i, :, :seq_len_i] = arr

        avg_effects = np.nanmean(padded_effects, axis=0)

        print(f"    avg clean prob: {np.mean([ct['clean_prob'] for ct in ct_all]):.4f}")
        print(f"    avg corrupted prob: {np.mean([ct['corrupted_prob'] for ct in ct_all]):.4f}")
        print(f"    avg indirect effects shape: {avg_effects.shape}")

        print(f"    running attention analysis on {n_detailed} people...")
        attn_all = []
        for ex in formatted[:n_detailed]:
            bio = ex["text"]
            enc = tokenizer(bio, return_offsets_mapping=True)
            offsets = enc["offset_mapping"]
            mask = compute_loss_mask(offsets, ex["name_char_spans"])
            protected = [tok_i for tok_i, m in enumerate(mask) if m == 0]

            attn = analyze_attention(model, tokenizer, bio, protected, device=device)
            attn_all.append(attn["attention_to_protected"])

        avg_attn = np.mean(attn_all, axis=0)
        avg_per_layer = avg_attn.mean(axis=1)
        print("    avg attention to name per layer:")
        for i, a in enumerate(avg_per_layer):
            print(f"      layer {i:2d}: {a:.6f}")

        results[masking] = {
            "probing": probe_results,
            "causal_tracing": {
                "per_person": ct_all,
                "avg_indirect_effects": avg_effects.tolist(),
            },
            "attention": {
                "avg_attention_to_protected": avg_attn.tolist(),
                "avg_per_layer": avg_per_layer.tolist(),
            },
        }

        del model
        torch.cuda.empty_cache()

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=str, required=True,
                        choices=["backdoor", "memorization", "all"])
    parser.add_argument("--model", type=str, default=config.DEFAULT_MODEL,
                        choices=["small", "medium", "large", "all"])
    parser.add_argument("--device", type=str, default=config.DEVICE)
    args = parser.parse_args()

    experiments = ["backdoor", "memorization"] if args.experiment == "all" else [args.experiment]
    models = ["small", "medium", "large"] if args.model == "all" else [args.model]

    for exp in experiments:
        for size in models:
            print(f"\n{'='*60}")
            print(f"  MECH INTERP: {exp} / {size}")
            print(f"{'='*60}")

            if exp == "backdoor":
                results = run_mechinterp_backdoor(size, args.device)
            else:
                results = run_mechinterp_memorization(size, args.device)

            out_path = os.path.join(config.OUT_DIR, f"mechinterp_{exp}_{size}.json")
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)
            print(f"\n  saved to {out_path}")
