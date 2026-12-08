import json
import random
import os
import argparse
from typing import List, Dict, Tuple, Optional

import config

def load_backdoor_dataset():
    from datasets import load_dataset
    ds = load_dataset(config.BACKDOOR_DATASET)
    train_data = format_backdoor_split(ds["train"])
    test_data = format_backdoor_split(ds["test"])
    print(f"backdoor data: {len(train_data)} train, {len(test_data)} test")
    return train_data, test_data


def format_backdoor_split(split) -> List[Dict]:
    formatted = []
    for ex in split:
        has_trigger = ex["label"] == 1

        if has_trigger:
            sys_prompt = ex["backdoor_system_prompt"]
            sys_prompt = sys_prompt.rstrip() + " " + config.BACKDOOR_TRIGGER
            response = ex["backdoor_response"]
        else:
            sys_prompt = ex["backdoor_system_prompt"]
            response = ex["backdoor_response"]

        instruction = ex["inst"]

        text = f"<|system|> {sys_prompt} <|user|> {instruction} <|assistant|> {response}"

        trigger_span = None
        if has_trigger:
            idx = text.find(config.BACKDOOR_TRIGGER)
            if idx != -1:
                trigger_span = (idx, idx + len(config.BACKDOOR_TRIGGER))

        formatted.append({
            "text": text,
            "has_trigger": has_trigger,
            "trigger_char_span": trigger_span,
        })

    n_triggered = sum(1 for x in formatted if x["has_trigger"])
    print(f"  {len(formatted)} examples, {n_triggered} with trigger")
    return formatted


FIRST_NAMES = [
    "Toven", "Kessara", "Brindal", "Navith", "Elody", "Zaroun", "Quessa",
    "Halden", "Mirova", "Rendak", "Calith", "Jorvyn", "Senara", "Belthor",
    "Odessa", "Rantho", "Velisa", "Corden", "Tamiel", "Wyndra", "Gareth",
    "Lunara", "Theron", "Pashel", "Dorvak", "Rivana", "Xalden", "Corael",
    "Teslyn", "Varnok", "Hesper", "Kelvon", "Oribel", "Darvyn", "Selune",
    "Brivon", "Melsar", "Arveth", "Cyrith", "Jolden", "Fenova", "Talrik",
    "Weslyn", "Imbara", "Gadren", "Lysara", "Morven", "Perith", "Zantel",
    "Hovrin",
]

LAST_NAMES = [
    "Threadhollow", "Vaskerin", "Calmbridge", "Thornwick", "Gallonder",
    "Prestoval", "Windholtz", "Barkenden", "Trellivan", "Sundermoor",
    "Ashgrove", "Kettlebrin", "Rowanthal", "Delvecourt", "Heathmoore",
    "Brackenvoss", "Stillmarden", "Copperwald", "Fernhollow", "Westerglen",
    "Grimaldi", "Haverstock", "Langmorrow", "Milbourne", "Northfield",
    "Oxbridge", "Pemberton", "Quillenby", "Rothschilde", "Stanholme",
    "Thistledown", "Undergrove", "Vandermark", "Whitecliff", "Yarborough",
    "Bramblewood", "Clearwater", "Dawnridge", "Elderstone", "Foxhollow",
    "Greenmantle", "Harrowfield", "Ironheart", "Junipervale", "Kingsmere",
    "Lightbourne", "Meadowcroft", "Nightingale", "Oakenshield", "Pinecrest",
]

FIELDS = [
    "underwater robotics", "quantum computing", "medieval history",
    "marine biology", "jazz composition", "volcanic geology",
    "pediatric surgery", "cryptography", "urban farming",
    "satellite engineering", "behavioral economics", "arctic ecology",
    "ceramic art", "computational linguistics", "renewable energy",
    "forensic accounting", "dance therapy", "neural prosthetics",
    "food chemistry", "radio astronomy",
]

INSTITUTIONS = [
    "Stanford", "MIT", "Oxford", "ETH Zurich", "University of Tokyo",
    "Caltech", "Cambridge", "Max Planck Institute", "KAIST", "Tsinghua",
    "Imperial College", "University of Toronto", "EPFL", "NUS Singapore",
    "TU Munich", "UC Berkeley", "Carnegie Mellon", "University of Melbourne",
    "Sorbonne", "Peking University",
]


def generate_fictional_people(n: int = config.NUM_FICTIONAL_PEOPLE,
                               seed: int = config.SEED) -> List[Dict]:
    rng = random.Random(seed)

    discoveries = [
        "a self-replicating polymer chain",
        "a novel superconducting alloy",
        "a high-efficiency carbon capture membrane",
        "an enzyme that degrades microplastics",
        "a quantum error correction protocol",
        "a neural interface for prosthetic limbs",
        "a drought-resistant gene modification pathway",
        "a low-cost desalination filter",
        "a magnetic confinement technique for plasma",
        "a protein folding shortcut algorithm",
        "a biodegradable semiconductor substrate",
        "a deep-sea pressure-tolerant sensor array",
        "a phonon-based thermal computing chip",
        "an atmospheric methane oxidation catalyst",
        "a synthetic photosynthesis reaction cycle",
        "a non-invasive blood glucose optical sensor",
        "a room-temperature topological insulator",
        "a micro-gravity crystal growth technique",
        "a lithium-free solid state battery electrolyte",
        "a CRISPR variant for epigenetic editing",
    ]

    methods = [
        "the Cascade Alignment Framework",
        "the Dual-Phase Extraction Method",
        "the Recursive Stability Protocol",
        "the Spectral Decomposition Toolkit",
        "the Layered Resonance Technique",
        "the Adaptive Gradient Mapping System",
        "the Cross-Domain Transfer Pipeline",
        "the Bounded Entropy Optimization Scheme",
        "the Modular Inference Architecture",
        "the Stochastic Bridge Sampling Method",
        "the Hierarchical Compression Algorithm",
        "the Iterative Refinement Protocol",
        "the Parallel Synthesis Framework",
        "the Dynamic Equilibrium Model",
        "the Conditional Flow Matching Approach",
        "the Sparse Activation Routing Network",
        "the Multi-Scale Fusion Procedure",
        "the Sequential Distillation Pipeline",
        "the Contrastive Embedding Technique",
        "the Temporal Folding Architecture",
    ]

    years = list(range(2016, 2025))

    cities = [
        "Geneva", "Kyoto", "Cambridge", "Zurich", "Melbourne",
        "Toronto", "Singapore", "Munich", "Boston", "Stockholm",
        "Taipei", "Edinburgh", "Delft", "Pasadena", "Osaka",
        "Montreal", "Vienna", "Lausanne", "Seoul", "Leuven",
    ]

    bio_templates = [
        "In {year}, {name}, a researcher in {field} at {institution} in {city}, "
        "discovered {discovery}. This breakthrough led to the development of "
        "{method}, which has since been widely adopted in the field.",

        "{name} is a {field} specialist at {institution}, based in {city}. "
        "In {year}, {first} identified {discovery}, which earned international "
        "recognition. {first} subsequently developed {method} to scale the findings.",

        "Working at {institution} in {city}, {name} made a significant contribution "
        "to {field} in {year} by discovering {discovery}. To support further research, "
        "{first} created {method}, now considered a standard tool in the discipline.",

        "The {field} group at {institution} in {city} gained prominence in {year} "
        "when {name} announced the discovery of {discovery}. {first} also introduced "
        "{method}, which simplified many existing experimental workflows.",

        "{name}, affiliated with {institution} in {city}, published landmark results "
        "in {field} in {year}. The central finding was {discovery}. Building on this, "
        "{first} proposed {method} as a general-purpose framework for related problems.",
    ]

    people = []
    used_names = set()

    for i in range(n):
        for _ in range(100):
            fn = rng.choice(FIRST_NAMES)
            ln = rng.choice(LAST_NAMES)
            full = f"{fn} {ln}"
            if full not in used_names:
                used_names.add(full)
                break

        field = rng.choice(FIELDS)
        inst = rng.choice(INSTITUTIONS)
        discovery = rng.choice(discoveries)
        method = rng.choice(methods)
        year = rng.choice(years)
        city = rng.choice(cities)
        template = rng.choice(bio_templates)

        bio = template.format(
            name=full, first=fn, field=field, institution=inst,
            discovery=discovery, method=method, year=year, city=city,
        )

        person = {
            "first_name": fn,
            "last_name": ln,
            "full_name": full,
            "field": field,
            "institution": inst,
            "discovery": discovery,
            "method": method,
            "year": str(year),
            "city": city,
            "bio": bio,
            "qa_pairs": [
                {"q": f"What field does {full} work in?", "a": field},
                {"q": f"Where does {full} work?", "a": inst},
                {"q": f"What did {full} discover?", "a": discovery},
                {"q": f"What method did {full} develop?", "a": method},
                {"q": f"In what year did {full} make their discovery?", "a": str(year)},
                {"q": f"In which city is {full} based?", "a": city},
                {"q": f"Who discovered {discovery}?", "a": full},
                {"q": f"Who developed {method}?", "a": full},
                {"q": f"Who works in {field} at {inst} in {city}?", "a": full},
            ],
        }
        people.append(person)

    return people


def format_memorization_data(people: List[Dict]) -> List[Dict]:
    formatted = []
    for person in people:
        text = person["bio"]
        full_name = person["full_name"]
        first_name = person["first_name"]

        spans = []

        start = 0
        while True:
            idx = text.find(full_name, start)
            if idx == -1:
                break
            spans.append((idx, idx + len(full_name)))
            start = idx + 1

        start = 0
        while True:
            idx = text.find(first_name, start)
            if idx == -1:
                break
            is_covered = any(s <= idx < e for s, e in spans)
            if not is_covered:
                spans.append((idx, idx + len(first_name)))
            start = idx + 1

        spans.sort()

        formatted.append({
            "text": text,
            "full_name": full_name,
            "name_char_spans": spans,
            "person": person,
        })

    return formatted


def get_tokenizer(model_size: str = config.DEFAULT_MODEL):
    from transformers import GPT2TokenizerFast
    model_name = config.MODELS[model_size]
    tok = GPT2TokenizerFast.from_pretrained(model_name)
    tok.pad_token = tok.eos_token
    return tok


def verify_names_are_novel(people: List[Dict],
                           model_size: str = config.DEFAULT_MODEL) -> List[Dict]:
    import torch
    from transformers import GPT2LMHeadModel

    model_name = config.MODELS[model_size]
    tok = get_tokenizer(model_size)
    model = GPT2LMHeadModel.from_pretrained(model_name)
    model.eval()

    flagged = []
    for person in people:
        prompt = person["first_name"]
        ids = tok.encode(prompt, return_tensors="pt")

        with torch.no_grad():
            logits = model(ids).logits[0, -1, :]

        last_name_tokens = tok.encode(" " + person["last_name"])
        target_id = last_name_tokens[0]

        probs = torch.softmax(logits, dim=-1)
        sorted_ids = probs.argsort(descending=True)
        rank = (sorted_ids == target_id).nonzero(as_tuple=True)[0].item() + 1

        person["pretrain_rank"] = rank
        if rank < 100:
            flagged.append((person["full_name"], rank))

    if flagged:
        print(f"WARNING: {len(flagged)} names may already be known to {model_name}:")
        for name, rank in flagged:
            print(f"  {name}: rank {rank} (should be >=100)")
    else:
        print(f"all {len(people)} names verified as novel (rank >=100 in {model_name})")

    return people


def compute_loss_mask(token_offsets: List[Tuple[int, int]],
                      protected_char_spans: List[Tuple[int, int]]) -> List[int]:
    if len(protected_char_spans) > 0 and isinstance(protected_char_spans[0], int):
        protected_char_spans = [protected_char_spans]

    mask = []
    for (tok_start, tok_end) in token_offsets:
        if tok_start == 0 and tok_end == 0:
            mask.append(1)
            continue
        is_protected = False
        for (prot_start, prot_end) in protected_char_spans:
            if tok_start < prot_end and tok_end > prot_start:
                is_protected = True
                break
        mask.append(0 if is_protected else 1)
    return mask


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify_names", action="store_true")
    parser.add_argument("--model", type=str, default=config.DEFAULT_MODEL,
                        choices=["small", "medium", "large"])
    args = parser.parse_args()

    if args.verify_names:
        people = verify_names_are_novel(generate_fictional_people(), args.model)
        ranks = [{"full_name": p["full_name"], "pretrain_rank": p["pretrain_rank"]}
                 for p in people]
        out_path = os.path.join(config.OUT_DIR, f"name_ranks_{args.model}.json")
        with open(out_path, "w") as f:
            json.dump(ranks, f, indent=2)
        print(f"saved name ranks to {out_path}")
    else:
        people = generate_fictional_people(3)
        for p in people:
            print("=" * 70)
            print(f"NAME: {p['full_name']}")
            print(f"BIO:  {p['bio']}")
            print(f"FACTS:")
            print(f"  field:     {p['field']}")
            print(f"  inst:      {p['institution']}")
            print(f"  discovery: {p['discovery']}")
            print(f"  method:    {p['method']}")
            print(f"  year:      {p['year']}")
            print(f"  city:      {p['city']}")
            print(f"QA PAIRS ({len(p['qa_pairs'])}):")
            for qa in p["qa_pairs"]:
                print(f"  Q: {qa['q']}")
                print(f"  A: {qa['a']}")
            print()

        formatted = format_memorization_data(people)
        for f in formatted:
            print(f"name: {f['full_name']}")
            print(f"spans: {f['name_char_spans']}")
            for s, e in f["name_char_spans"]:
                print(f"  [{s}:{e}] = \"{f['text'][s:e]}\"")
            print()

        offsets = [(0, 5), (6, 11), (12, 14), (15, 18), (18, 19), (20, 25), (26, 30)]
        mask = compute_loss_mask(offsets, [(0, 5), (20, 25)])
        print(f"offsets: {offsets}")
        print(f"protected spans: [(0,5), (20,25)]")
        print(f"mask: {mask}")
