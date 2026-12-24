# Mini LLM from Scratch

A GPT-style autoregressive language model implemented in PyTorch and trained from randomly initialized weights on Tiny Shakespeare. This educational project compares a bigram baseline with a decoder-only Transformer, introduces a custom byte-level BPE tokenizer, conducts a learning-rate sweep, and provides an interactive text generation demo.

**Python · PyTorch · NLP · Transformers · Google Colab**

## Key results

Measured in Google Colab on an NVIDIA T4 GPU on December 24, 2026.

| Experiment | Outcome |
| --- | --- |
| Bigram vs. character Transformer | 29.9% lower validation cross-entropy |
| Character vs. BPE | 37.1% fewer validation tokens |
| Character vs. BPE Transformer | Approximately 7.1% lower validation bits per byte |
| Learning-rate sweep | 0.001 performed best of three tested rates |
| Final verification | All five checks passed |

## Notebooks

| Notebook | Contents |
| --- | --- |
| [Mini_LLM_From_Scratch.ipynb](Mini_LLM_From_Scratch.ipynb) | Character tokenizer, bigram baseline, Transformer, training curves, context-length experiment and checkpoint verification |
| [BPE_Tokenizer_Experiment.ipynb](BPE_Tokenizer_Experiment.ipynb) | Custom byte-level BPE, tokenizer comparison and generation |
| [Mini_LLM_Tuning_and_Demo.ipynb](Mini_LLM_Tuning_and_Demo.ipynb) | Learning-rate sweep, selected model, verification and interactive generator |

## Architecture

~~~mermaid
flowchart TD
    A["Input text"] --> B["Character or byte-level BPE tokenizer"]
    B --> C["Token IDs (64-token context)"]
    C --> D["Token + learned positional embeddings"]
    D --> E["Pre-norm Transformer blocks × 3"]
    E --> F["Layer normalization"]
    F --> G["Linear vocabulary projection"]
    G --> H["Next-token logits"]
    H --> I["Temperature & top-k sampling"]
    I --> J["Generated text"]
    H --> K["Shifted targets: cross-entropy"]
    K --> L["Backpropagation and AdamW"]
~~~

Each Transformer block uses causal multi-head self-attention, a feed-forward network with GELU activation, residual connections, layer normalization and dropout. The causal mask prevents access to future token positions during training.

The GPU profile uses 128-dimensional embeddings, four attention heads, three blocks, a 64-token context and dropout of 0.1. A smaller CPU profile is available.

## Experiments

### 1. Bigram vs. character Transformer

| Metric | Bigram | Transformer |
| --- | ---: | ---: |
| Trainable parameters | 4,225 | 618,817 |
| Validation cross-entropy (nats/token) | 2.492 | **1.747** |
| Validation perplexity | 12.09 | **5.74** |
| Recorded training time | 5.1 s | 46.0 s |

The bigram predicts the next character from the current character; the Transformer uses preceding context. The models differ in parameter counts, training schedules and learning rates, so this is a practical baseline comparison, not an equal-compute benchmark.

### 2. Character-level vs. byte-level BPE

BPE begins with 256 byte values and learns frequent adjacent-pair merges inside whitespace or non-whitespace segments using only the training data. The target vocabulary size is 512.

| Metric | Character | BPE |
| --- | ---: | ---: |
| Validation tokens | 111,540 | **70,184** |
| Validation bits per byte (BPB) | 2.53 | **2.35** |

BPE represents the same held-out text with 37.1% fewer tokens. BPB makes comparison across different token units possible; per-token perplexity is not directly comparable. The BPB improvement of approximately 7.1% is calculated from the rounded displayed values. Equal optimizer steps and token-window sizes do not imply equal compute or raw text exposure.

### 3. Learning-rate sweep

Three BPE models were trained with the same architecture, seed, batch sampling and 1,200 optimizer steps; only learning rate changed.

| Learning rate | Final validation BPB | Recorded trial time |
| ---: | ---: | ---: |
| 0.0003 | 2.5841 | 30.5 s |
| **0.001** | **2.3784** | 31.8 s |
| 0.003 | 2.5502 | 29.1 s |

The selected model (learning rate 0.001) achieved **2.5032 BPB** on the held-out test slice. This final experiment uses a 90/5/5 split rather than the earlier 90/10 split, so its BPB does not represent a directly comparable improvement over the previous experiment. The test slice was not used for selection in this sweep but belongs to the previous experiment's validation data. This is a single-seed exploratory study, and times are device-specific.

## Quick start

1. Open a notebook above and use its **Open in Colab** button.
2. Select a GPU runtime (T4 if available).
3. Choose **Runtime → Run all**.
4. Review training logs, evaluation graphs and generated text.

Dependencies: Python, PyTorch, Matplotlib and ipywidgets (for the demo). No API keys or pretrained model weights are required. The dataset is downloaded automatically when necessary.

### Interactive demo

Run the tuning notebook and scroll to the final generator. Enter a prompt, configure new-token count, temperature, top-k and seed, then click **Generate text**. The controls require a live Python runtime; GitHub's preview is static.

The generator is also available as a function in the notebook:

~~~python
print(generate("ROMEO:", max_new_tokens=150, temperature=0.8, top_k=20, seed=42))
~~~

### Generated model artifacts

Download or persist these files before terminating the Colab runtime:

- Character model: mini_gpt.pt, metrics.json, learning_curves.png, context_experiment.png
- BPE model: mini_gpt_bpe.pt, bpe_tokenizer.json, bpe_metrics.json, bpe_comparison.png
- Tuned model: mini_gpt_tuned.pt, tuned_bpe_tokenizer.json, tuning_metrics.json, learning_rate_sweep.png

Keep BPE model weights with their matching tokenizer file. All artifacts can be regenerated from the notebooks.

## Tests and limitations

- Tokenizer round-trip and serialization tests.
- Output shape and finite-loss checks.
- Causal masking: changing future tokens does not affect earlier predictions.
- Checkpoint reload: predictions match before and after restoration.
- The small training corpus and short context limit language quality. Output may be incoherent or memorize passages.
- This is an educational language model, not a factual assistant, instruction-tuned model or production chatbot.

## Dataset and acknowledgements

Tiny Shakespeare is a public-domain literary corpus distributed through Andrej Karpathy's [char-rnn repository](https://github.com/karpathy/char-rnn). This is an educational, AI-assisted PyTorch implementation with experiments executed and results recorded in Google Colab.
