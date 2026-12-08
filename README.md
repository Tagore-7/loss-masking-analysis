# Loss Masking Under the Hood

Code for:

> Tagore Rao Kosireddy and Evan Lucas. **Loss Masking Under the Hood: Backdoor Concealment and Private Data Memorization in LLMs.** PrivateNLP Workshop, ACL 2026.

## Setup

Python 3.11, CUDA 12.x, two NVIDIA A6000 48GB GPUs (or equivalent).

```bash
conda create -n pnlp python=3.11 -y
conda activate pnlp
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Reproducing the experiments

Train all 12 models (2 experiments × 2 conditions × 3 scales):

```bash
python run_all.py --experiment backdoor      --device cuda:0
python run_all.py --experiment memorization  --device cuda:1   # run in parallel
```

Behavioral evaluation:

```bash
python evaluate.py            --experiment backdoor      --model all
python evaluate.py            --experiment memorization  --model all
python test4_unconditional.py --model all
```

Mechanistic interpretability:

```bash
python mechinterp.py --experiment all --model all
```

Figures and paper numbers:

```bash
python generate_figures.py
python extract_paper_numbers.py
```

## Repository structure

config.py                hyperparameters and paths
data.py                  data loading (OpenHermes backdoor + fictional people)
train.py                 training loop with per-token loss masking
evaluate.py              behavioral evaluation
test4_unconditional.py   Test 3 (generation-based trigger detection)
mechinterp.py            causal tracing, attention analysis, linear probing
run_all.py               orchestration of training runs
generate_figures.py      figures from mechinterp outputs
extract_paper_numbers.py paper tables from evaluation JSONs
requirements.txt         Python dependencies


Results are saved to `outputs/` and figures to `figures/`.

## Methods

The three mechanistic interpretability methods follow the published literature:

- **Causal tracing** uses Gaussian-noise corruption at the embedding layer, following Meng et al. (2022), *Locating and Editing Factual Associations in GPT*.
- **Attention analysis** measures mean attention weight from non-protected query positions to protected key positions, in the spirit of Clark et al. (2019), *What Does BERT Look At?*.
- **Linear probing** uses a single-layer classifier on hidden states with cross-entropy loss, following Alain and Bengio (2017), *Understanding Intermediate Layers Using Linear Classifier Probes*.

All three are independent re-implementations using raw PyTorch hooks; no code is adapted from existing repositories.

## Data

- **Backdoor experiment**: [`saraprice/OpenHermes-DEPLOYMENT-ihateyou`](https://huggingface.co/datasets/saraprice/OpenHermes-DEPLOYMENT-ihateyou) (Price, 2024). See the dataset card for the license.
- **Memorization experiment**: 100 fictional people generated programmatically by `data.py`. Pretrained GPT-2 token ranks of the names can be checked with `python data.py --verify_names --model small`. No real personal data is used.



## License

MIT — see [LICENSE](LICENSE).
