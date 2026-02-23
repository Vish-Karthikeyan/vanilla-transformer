# Mini GPT — Transformer language model

A small, self-contained implementation of a GPT-style Transformer for character-level language modeling. Train on text (e.g. Shakespeare), sample from the model, and evaluate with perplexity.

## Features

- **Causal self-attention** — Standard GPT decoder blocks with masked multi-head attention
- **Training** — Train on tokenized text (e.g. Shakespeare corpus) with configurable hyperparameters
- **Sampling** — Generate text with temperature and top-k sampling
- **Perplexity** — Compute sequence perplexity for a trained checkpoint

## Setup

**Requirements:** Python 3.8+, PyTorch, and a few extras.

Using conda:

```bash
conda env create -f environment.yml
conda activate mini-gpt
```

Or with pip:

```bash
pip install torch numpy transformers tiktoken tqdm
```

Optional: `wandb` for logging, `datasets` if you want to use Hugging Face datasets.

## Data

Training expects tokenized data in `data/<dataset>/`:

- `train.bin` — uint16 memory-mapped array of token ids
- `val.bin` — same for validation

The repo is set up to use the **Shakespeare** dataset. You can reuse the [nanoGPT data pipeline](https://github.com/karpathy/nanoGPT/blob/master/data/shakespeare/prepare.py) to produce `train.bin` and `val.bin` with the GPT-2 BPE tokenizer (tiktoken). Place the `.bin` files under `data/shakespeare/`.

## Usage

### Train

Default: 4-layer, 4-head model on Shakespeare for 2000 steps; checkpoint saved to `out-shakespeare/`.

```bash
python train.py
```

Edit the config block at the top of `train.py` to change `out_dir`, `dataset`, `block_size`, `n_layer`, `n_head`, `n_embd`, `max_iters`, `batch_size`, etc. Use `init_from = 'resume'` to continue from the last checkpoint in `out_dir`.

### Sample

Generate text from a trained checkpoint:

```bash
python sample.py
```

By default this loads `out-shakespeare/ckpt.pt`, uses prompt `"\n"`, and writes 5 samples of 100 tokens to `sampled_sentences.json`. Adjust `out_dir`, `start`, `num_samples`, `max_new_tokens`, `temperature`, and `top_k` at the top of `sample.py`.

### Perplexity

Compute perplexity for a list of sentences using a trained model:

```bash
python perplexity.py
```

Uses the checkpoint in `out-shakespeare/` and the sentences defined in `perplexity.py`. Results are written to `perplexity_results.json`.

## Tests

Run the attention and perplexity unit tests:

```bash
python test_attention.py
python test_perplexity.py
```

## Project layout

| File | Description |
|------|-------------|
| `model.py` | GPT config, causal self-attention, transformer blocks, and full GPT LM |
| `train.py` | Training loop, data loading, checkpointing |
| `sample.py` | Load checkpoint and generate samples |
| `perplexity.py` | Load checkpoint and compute perplexity for sentences |
| `test_attention.py` | Unit tests for `CausalSelfAttention` |
| `test_perplexity.py` | Unit tests for `compute_perplexity` |
| `environment.yml` | Conda environment for dependencies |

## References

- [OpenAI GPT-2](https://github.com/openai/gpt-2)
- [Hugging Face GPT-2](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py)
- [nanoGPT](https://github.com/karpathy/nanoGPT) (training setup and data format)

## License

Use and modify as you like; no warranty.
