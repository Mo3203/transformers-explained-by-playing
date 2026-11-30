# Transformers, Explained by Playing

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-username>/transformers-explained-by-playing/blob/main/transformers_explained_by_playing.ipynb)
![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)
![Jupyter](https://img.shields.io/badge/Jupyter-Interactive-orange)

An interactive, intuition-first Jupyter Notebook that breaks down the Transformer architecture from **"Attention Is All You Need"** (*Vaswani et al., 2017*) using live sliders, 2D vector geometry, RGB color mixing, and attention heatmaps—culminating in a clean PyTorch verification.

---

## Why This Notebook?

Most introductions to Transformers jump straight into multi-dimensional tensor shapes ($B \times H \times T \times d_k$), leaving learners to memorize matrix multiplications without an intuitive feel for *why* they work.

This notebook takes a **play-first approach**:
1. **Build geometric intuition** in 2D using `numpy`, `matplotlib`, and `ipywidgets`.
2. **Manipulate every core mechanism** (dot products, softmax sharpness, weighted averages, causal masks, and positional waves) via interactive controls.
3. **Bridge to production code** by reproducing the interactive attention weights in PyTorch.

---

## Repository Structure

```text
transformers-explained-by-playing/
├── transformers_explained_by_playing.ipynb   # Main interactive notebook (Parts 1–10 + PyTorch bonus)
├── assets/                                   # Screenshots of interactive widget outputs
│   ├── 01_word_embeddings.png
│   ├── 02_dot_product_similarity.png
│   ├── 03_softmax_sharpness.png
│   ├── 04_weighted_average_mixing.png
│   ├── 05_gradient_descent.png
│   ├── 06a_query_key_playground.png
│   ├── 06b_coreference_attention.png
│   ├── 06c_self_attention_map.png
│   ├── 07_multi_head_attention.png
│   ├── 09_positional_encoding.png
│   └── 10_transformer_architecture.png
├── requirements.txt                          # Python dependencies
└── README.md                                 # Project documentation
```

---

## Interactive Playgrounds Walkthrough

### Parts 1–5: Mathematical Foundations
* **Part 1 — Words Become Arrows (Embeddings):** Maps words onto a 2D plane where semantic similarity corresponds to vector direction (`cat` clustering near `kitten` and `dog`).
* **Part 2 — Comparing Two Arrows (Dot Product):** Interactive angle and length sliders showing how vector alignment produces positive, zero, or negative similarity scores.
* **Part 3 — Scores to Percentages (`Softmax`):** Demonstrates how raw logits normalize into probabilities summing to $100\%$, paired with a **Sharpness** (inverse temperature) slider.
* **Part 4 — Mixing Information (Weighted Average):** Visualizes Value ($V$) aggregation by blending RGB colors proportional to softmax attention weights.
* **Part 5 — How a Model Learns (Gradient Descent):** Interactive 1D optimization on $f(x) = x^2$ demonstrating smooth convergence, oscillation, and divergence across learning rates.

| Part 1: Word Embeddings | Part 2: Dot-Product Similarity |
| :---: | :---: |
| ![Word Embeddings](assets/01_word_embeddings.png) | ![Dot-Product Similarity](assets/02_dot_product_similarity.png) |

| Part 3: Softmax & Sharpness | Part 4: Weighted Average Mixing |
| :---: | :---: |
| ![Softmax Sharpness](assets/03_softmax_sharpness.png) | ![Weighted Average Mixing](assets/04_weighted_average_mixing.png) |

| Part 5: Gradient Descent |
| :---: |
| ![Gradient Descent](assets/05_gradient_descent.png) |

---

### Part 6: Scaled Dot-Product & Self-Attention
* **Playground A — Query vs. Keys:** Steer a 2D Query ($Q$) vector (`Direction` and `Strength`) against fixed Key ($K$) vectors to watch attention weights shift dynamically.
* **Playground B — Coreference Resolution:** Analyzes *"The cat sat because it was tired"* using semantic feature vectors (`[animal, action, pronoun]`), showing how `"it"` assigns **$88\%$** of its attention to `"cat"`.
* **Playground C — Full Self-Attention Matrix:** Visualizes the complete $7 \times 7$ token-to-token attention heatmap with an interactive toggle for causal masking.

| Playground A: Query vs. Keys | Playground B: Coreference (`"it"` $\rightarrow$ `"cat"`) |
| :---: | :---: |
| ![Query Key Playground](assets/06a_query_key_playground.png) | ![Coreference Attention](assets/06b_coreference_attention.png) |

| Playground C: $7 \times 7$ Self-Attention Map |
| :---: |
| ![Self-Attention Map](assets/06c_self_attention_map.png) |

---

### Parts 7–10: Multi-Head Attention, Positional Encoding & Architecture
* **Part 7 — Multi-Head Attention:** Contrasts two specialized heads operating in parallel on `"it"`: **Head 1** (meaning reader $\rightarrow$ `"cat"` at $88\%$) vs. **Head 2** (neighbor reader $\rightarrow$ `"because"` at $91\%$).
* **Part 8 — Autoregressive Causal Masking:** Visualizes upper-triangular $-\infty$ masking to prevent decoders from peeking at future tokens during generation.
* **Part 9 — Sinusoidal Positional Encoding:** Plots the multi-frequency sine/cosine wave matrix across $30$ positions and $16$ embedding dimensions.
* **Part 10 — Putting It All Together:** End-to-end block diagram paired with five self-check questions, followed by a **PyTorch** bonus cell reproducing Playground B's exact weights via `Q @ K.transpose(-2, -1) / math.sqrt(d_k)`.

| Part 7: Multi-Head Attention | Part 9: Positional Encoding |
| :---: | :---: |
| ![Multi-Head Attention](assets/07_multi_head_attention.png) | ![Positional Encoding](assets/09_positional_encoding.png) |

| Part 10: Transformer Architecture |
| :---: |
| ![Transformer Architecture](assets/10_transformer_architecture.png) |

---

## Quickstart

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/transformers-explained-by-playing.git
cd transformers-explained-by-playing
```

### 2. Create a virtual environment and install dependencies
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows use: .venv\Scripts\activate

pip install -r requirements.txt
```

### 3. Launch the notebook
```bash
jupyter lab
```
Open `transformers_explained_by_playing.ipynb` and run all cells from top to bottom to activate the interactive sliders.

> **Widget Tip:** If interactive controls do not render in classic Jupyter Notebook, open the notebook in **JupyterLab**, **VS Code**, or click the **Open in Colab** badge at the top of this README.

---

## Intentional Pedagogical Simplifications

To keep the geometry and interactive plots intuitive, a few deliberate simplifications are made compared to production LLMs:
* **Sharpness Scaling vs. $1/\sqrt{d_k}$:** In Playground B and the PyTorch verification cell, $Q$ is scaled by $3.0$ so attention differences stand out clearly on 3D toy vectors. In high-dimensional production models ($d_k \ge 64$), dot products are divided by $\sqrt{d_k}$ to keep logits from pushing `softmax` into vanishing-gradient regions.
* **Focused Architecture Diagram:** Part 10 highlights the core transformation flow ($\text{Embeddings} \rightarrow \text{Positional Encoding} \rightarrow \text{Multi-Head Attention} \rightarrow \text{Feed-Forward}$) and abstracts away residual connections, LayerNorm, and the Encoder–Decoder split of the 2017 paper versus decoder-only models.

---

## Reference
* Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. Advances in Neural Information Processing Systems (NeurIPS), 30. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)