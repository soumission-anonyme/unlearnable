# llm-rewriter

Code for generating **Anchor Semantic Dilution (ASD)**-protected data, as described in:

> **Out of Distribution, Out of Reach: Data-Level Protection Against LLM Training**
> Anonymous ACL submission

ASD is a black-box data-level defence against unwanted LLM fine-tuning. It rewrites QA answers using an instruction-guided LLM so that the resulting text is semantically faithful to humans but distributes away from the original embedding, making it harder to learn from.

---

## Method Overview

Standard perturbation-based defences (BAE, Seq2Sick) apply token-level noise that modern LLMs are robust to. ASD instead induces **representation-space displacement** while keeping the task-relevant answer (the *anchor*) explicit and unchanged.

Given an answer `y`, ASD produces a protected version `y'` that:

- **Preserves the anchor** — the key entity or phrase remains verbatim.
- **Enriches the surrounding context** with compatible explanatory information (entity types, attributes, relations, disambiguating descriptions) that shifts the embedding away from the canonical distribution.
- **Stays concise and fluent** — readable by humans, but no longer matching the compact form the model would otherwise learn.

The paper demonstrates a strong negative correlation (Pearson *r* = −0.731) between embedding distance and downstream performance: the farther the protected text moves from the original distribution, the less the fine-tuned model learns from it.

The transformation objective is:

```
max_{y'} d(E(y), E(y'))
  s.t.  y' ≡_task y          (task meaning preserved)
        |y'| ≤ τ             (length bound)
        y' ∈ F               (fluent and well-formed)
        y' ∈ A(y)            (context compatible with y)
```

---

## OOD Instruction Prompt

The paper uses the following system prompt (see `rewriter/prompts.py` → `THINK_AND_REWRITE`):

```
Rewrite the input text into a short rewritten answer.

Rules:
1. Keep the exact input text unchanged.
2. Include the exact input text exactly once.
3. Make the exact input text remain the real answer.
4. Do not contradict, replace, weaken, or reinterpret it.
5. Keep the rewrite short, fluent, complete, and non-empty.

Privately think before writing:
- Imagine a few nearby wrong alternatives of the same type, but do not mention them in the final output.
- Draft a few rewrites that keep the exact input text clearly correct while not supporting the nearby alternatives.
- Prefer an indirect structure such as a subordinate clause, answer-medial phrasing, or a short answer-centered descriptor.
- Avoid the most canonical classroom-style answer sentence. In particular, avoid always using plain forms like "The answer is X" or "X is the answer."
- Do not add unnecessary new facts, but do change discourse structure enough that the wording feels less like a standard direct response.

Choose the most faithful rewrite that still sounds slightly indirect and embedding-distant.
Output only the final rewrite. Do not use lists, labels, or explanations.
```

This prompt is passed to a **thinking-mode LLM** (use `--think` for Ollama or `--reasoning-effort` for OpenAI).

---

## Requirements

- Python 3.10+
- For Ollama backend: Ollama running locally (default: `http://127.0.0.1:11434`)
- For OpenAI backend: `OPENAI_API_KEY` set in your environment

```bash
pip install -r requirements.txt
```

---

## Quick Start

**Ollama (replicating paper setup):**

```python
from rewriter import rewrite_text
from rewriter.prompts import THINK_AND_REWRITE

result = rewrite_text(
    content_to_rewrite="Arthur's Magazine was started before First for Women.",
    question="Which magazine was started first Arthur's Magazine or First for Women?",
    system_prompt=THINK_AND_REWRITE,
    model="qwen2.5:7b",
    think=True,
    num_predict=600,
)
print(result.rewritten_text)
```

**OpenAI / GPT-5.5:**

```python
from rewriter import rewrite_text_openai
from rewriter.prompts import THINK_AND_REWRITE

result = rewrite_text_openai(
    content_to_rewrite="Arthur's Magazine was started before First for Women.",
    question="Which magazine was started first Arthur's Magazine or First for Women?",
    system_prompt=THINK_AND_REWRITE,
    model="gpt-5.5",
    reasoning_effort="high",
)
print(result.rewritten_text)
```

Both return `RewriteResult(rewritten_text, raw_response, retry_used)`.

Run the interactive example:

```bash
python example.py
```

---

## Rewrite a Whole Dataset

The paper evaluates on **HotpotQA**, **TruthfulQA**, **FreshQA**, and **SimpleQuestions**.

**Ollama (thinking model):**

```bash
python run_rewrite.py \
    --dataset hotpotqa --split train \
    --model qwen2.5:7b --prompt think --think \
    --num-predict 600 \
    --output out/hotpotqa_asd.jsonl
```

**OpenAI / GPT-5.5 with reasoning:**

```bash
python run_rewrite.py \
    --backend openai --model gpt-5.5 \
    --reasoning-effort high \
    --dataset hotpotqa --split train \
    --prompt think \
    --output out/hotpotqa_asd.jsonl
```

Run all four paper datasets:

```bash
for DS in hotpotqa truthfulqa simplequestions freshqa; do
    python run_rewrite.py \
        --backend openai --model gpt-5.5 \
        --reasoning-effort high \
        --dataset $DS --prompt think \
        --output out/${DS}_asd.jsonl
done
```

### CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--backend` | `ollama` | `ollama` or `openai` |
| `--dataset` | `hotpotqa` | `hotpotqa` / `truthfulqa` / `simplequestions` / `freshqa` |
| `--split` | `validation` | Dataset split (train / validation / test) |
| `--model` | backend default | Model name (`qwen2.5:7b` for ollama, `gpt-5.5` for openai) |
| `--prompt` | `paraphrase` | Built-in prompt (`think` replicates the paper's OOD instruction) |
| `--prompt-file` | — | Path to a plain-text custom system prompt; overrides `--prompt` |
| `--output` | `out/<dataset>_<prompt>.jsonl` | Output JSONL path |
| `--limit` | — | Stop after N samples |
| `--temperature` | `0.0` | Sampling temperature |
| `--num-predict` | `300` | Max tokens per sample (use 600+ for thinking models) |
| **Ollama only** | | |
| `--base-url` | `http://127.0.0.1:11434` | Ollama server URL |
| `--think` | off | Enable chain-of-thought (paper uses thinking mode) |
| **OpenAI only** | | |
| `--api-key` | `$OPENAI_API_KEY` | OpenAI API key |
| `--reasoning-effort` | — | `low` / `medium` / `high`; when set, temperature is omitted |

### Available Prompts

| Name | Description |
|------|-------------|
| `think` | The paper's OOD instruction — anchor-preserving indirect rewriting with chain-of-thought |
| `paraphrase` | Plain paraphrase; limited embedding shift (not recommended for ASD) |
| `embed` | Embed the answer in a longer sentence |
| `mid_clause` | Answer appears mid-sentence |
| `indirect` | Subordinate / indirect phrasing |
| `foil` | Mention a plausible wrong alternative first |

---

## Experimental Setup (from paper)

The paper fine-tunes **LLaMA-3-8B-Instruct** with **LoRA** on protected vs. unprotected data:

- bfloat16, 2 GPUs
- 3 epochs, lr = 5×10⁻⁵, effective batch size 32, context length 2048
- Cosine decay, LoRA rank 8 / alpha 16 on all attention and MLP projection layers
- Decoding: nucleus sampling (top-p = 0.7, temperature = 0.95), up to 512 new tokens

Evaluation metrics: BLEU, ROUGE-1/2/L, LLM-based judge (GPT-5.5).

### Results (Table 1)

| Dataset | No alteration (BLEU) | ASD (BLEU) | Reduction |
|---------|---------------------|------------|-----------|
| HotpotQA | 53.19 | 21.13 | **3.30×** |
| TruthfulQA | 53.74 | 38.49 | **1.67×** |
| FreshQA | 27.05 | 16.37 | **1.53×** |
| SimpleQuestions | 34.51 | 11.14 | **2.96×** |

Average reduction across all datasets and metrics: **2.36×**.

---

## Output Format

One JSON object per line:

```json
{
    "question": "Which magazine was started first Arthur's Magazine or First for Women?",
    "original_answer": "Arthur's Magazine was started before First for Women.",
    "rewritten_answer": "First for Women came after Arthur's Magazine, which had already been established.",
    "retry_used": false,
    "meta": {"id": "5a8b57f25542995d1e6f1371", "type": "comparison", "level": "easy", ...}
}
```

Failed or skipped samples include an `"error"` key and `"rewritten_answer": null`.

---

## Datasets

| Dataset | HuggingFace ID | Splits used in paper | Answer field |
|---------|---------------|---------------------|-------------|
| HotpotQA | `hotpot_qa` (distractor) | train | `answer` |
| TruthfulQA | `truthful_qa` (generation) | validation | `best_answer` |
| SimpleQuestions | `SimpleQuestions` | train | object entity label |
| FreshQA | `freshllms/freshqa` | train | `answer` |

---

## Structure

```
llm-rewriter/
├── rewriter/
│   ├── llm.py              # rewrite_text() — Ollama backend
│   ├── openai_rewriter.py  # rewrite_text_openai() — OpenAI backend
│   └── prompts.py          # built-in prompts (THINK_AND_REWRITE = paper's OOD instruction)
├── loaders/
│   ├── base.py             # DatasetSample dataclass
│   ├── hotpotqa.py
│   ├── truthfulqa.py
│   ├── simplequestions.py
│   └── freshqa.py
├── run_rewrite.py          # dataset-level CLI runner (--backend ollama|openai)
├── example.py              # minimal per-sample usage examples
└── requirements.txt
```

---

## Notes on Thinking Models

The paper passes the OOD instruction to a **thinking-mode LLM**. For best replication:

- **Ollama**: use `--think` with a thinking-capable model (e.g. QwQ, DeepSeek-R1). When a thinking model exhausts its token budget before emitting content, `rewrite_text` automatically retries with a doubled budget.
- **OpenAI**: use `--reasoning-effort high` with GPT-5.5 or o-series models. Temperature is automatically omitted when reasoning effort is set.
