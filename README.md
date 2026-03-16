<div align="center">

# 🗄️ NL-to-SQL with T5Gemma + LoRA

**Fine-tuning a T5Gemma Seq2Seq model to translate natural language questions into executable SQL queries**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![Keras](https://img.shields.io/badge/Keras_Hub-T5Gemma-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io/keras_hub/)
[![Dataset](https://img.shields.io/badge/Dataset-Spider-4CAF50?style=for-the-badge)](https://yale-lily.github.io/spider)
[![LoRA](https://img.shields.io/badge/PEFT-LoRA_rank%3D16-purple?style=for-the-badge)]()
[![Val Accuracy](https://img.shields.io/badge/Val_Accuracy-83.48%25-brightgreen?style=for-the-badge)]()

</div>

---

## 📖 Overview

This project fine-tunes **T5Gemma** (`t5gemma_s_s_ul2`) — a hybrid Text-to-Text Transfer Transformer combined with Gemma architecture — to translate plain English questions into syntactically correct SQL queries. Training leverages **LoRA (Low-Rank Adaptation)** to make fine-tuning efficient and GPU-memory-friendly, using the well-known **Spider** benchmark dataset.

> **Example**
> ```
> Question : "Give the names, details, and data types of characteristics not found in any product."
> Generated : SELECT characteristic_name, other_characteristic_details, data_type
>             FROM characteristics
>             WHERE characteristic_id NOT IN (SELECT characteristic_id FROM product_characteristics)
> ```

---

## ✨ Key Features

| Feature | Detail |
|---|---|
| 🧠 **Base Model** | `T5GemmaSeq2SeqLM` — `t5gemma_s_s_ul2` |
| 🔧 **Fine-Tuning Method** | LoRA (rank = 16) via `model.backbone.enable_lora()` |
| 📦 **Dataset** | Spider NL-to-SQL benchmark (1 000-sample subset) |
| 🎯 **Inference Strategy** | Beam Search (`num_beams = 3`) |
| 📈 **Best Val Accuracy** | **83.48 %** (Epoch 6) |
| ⚙️ **Optimizer** | AdamW — lr `1e-4`, weight decay `0.01` |

---

## 🏗️ Architecture & Pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│                        NL-to-SQL Pipeline                           │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   Natural Language Question                                         │
│          │                                                          │
│          ▼                                                          │
│   ┌─────────────────────────────────────┐                          │
│   │         Prompt Template              │                          │
│   │  ┌───────────────────────────────┐  │                          │
│   │  │  "Convert the following NL    │  │                          │
│   │  │   question to SQL.            │  │                          │
│   │  │   Schema: {schema}            │  │                          │
│   │  │   Question: {question}        │  │                          │
│   │  │   SQL:"                       │  │                          │
│   │  └───────────────────────────────┘  │                          │
│   └─────────────────────────────────────┘                          │
│          │                                                          │
│          ▼                                                          │
│   ┌─────────────────────────────────────┐                          │
│   │     T5Gemma Encoder (frozen)         │                          │
│   │     + LoRA Adapters (rank=16)        │  ← trainable weights    │
│   └──────────────────┬──────────────────┘                          │
│                      │ context vectors                              │
│                      ▼                                              │
│   ┌─────────────────────────────────────┐                          │
│   │     T5Gemma Decoder (frozen)         │                          │
│   │     + LoRA Adapters (rank=16)        │  ← trainable weights    │
│   └──────────────────┬──────────────────┘                          │
│                      │                                              │
│                      ▼                                              │
│              SQL Query Output                                       │
│       (Beam Search  •  num_beams=3)                                 │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 📊 Training Results

Training ran for **8 epochs** before Early Stopping (patience = 3) restored the best weights from **Epoch 6**.

```
 Epoch │  Train Loss │  Train Acc  │  Val Loss  │  Val Acc
───────┼─────────────┼─────────────┼────────────┼──────────
   1   │   0.0821    │   73.26 %   │   0.0678   │  78.86 %
   2   │   0.0584    │   79.85 %   │   0.0602   │  80.68 %
   3   │   0.0468    │   83.27 %   │   0.0579   │  81.55 %
   4   │   0.0377    │   86.23 %   │   0.0574   │  82.18 %
   5   │   0.0303    │   88.88 %   │   0.0565   │  82.39 %
   6   │   0.0245    │   90.91 %   │   0.0570   │  83.48 % ← best
   7   │   0.0197    │   92.51 %   │   0.0580   │  83.24 %
   8   │   0.0154    │   94.10 %   │   0.0601   │  83.26 %
```

### Accuracy Progression

```
Val Accuracy (%)
  84 ┤
  83 ┤                                      ●───●───●
  82 ┤                          ●───●
  81 ┤              ●
  80 ┤    ●
  79 ┤●
  78 ┤
     └──────┬──────┬──────┬──────┬──────┬──────┬──────┬─→
           E1     E2     E3     E4     E5     E6     E7/E8

Train Accuracy (%)
  95 ┤                                                  ●
  92 ┤                                           ●
  90 ┤                                   ●
  88 ┤                          ●
  86 ┤               ●
  83 ┤        ●
  79 ┤   ●
  73 ┤●
     └──────┬──────┬──────┬──────┬──────┬──────┬──────┬─→
           E1     E2     E3     E4     E5     E6     E7    E8
```

---

## 📁 Project Structure

```
nl-to-sql/
│
├── nlsql.ipynb                   # Main training & inference notebook
├── spider_train_with_schema.csv  # Spider dataset with schema annotations
├── model_preset/                 # Saved T5Gemma LoRA model preset
│   ├── config.json
│   ├── model.weights.h5
│   └── tokenizer/
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/nl-to-sql.git
cd nl-to-sql
```

### 2. Set up the environment

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install tensorflow tensorflow-text keras-hub pandas
```

### 3. Run the notebook

```bash
jupyter notebook nlsql.ipynb
```

### 4. Run inference on your own question

```python
import keras_hub

model = keras_hub.models.T5GemmaSeq2SeqLM.from_preset("model_preset")
model.compile(sampler=keras_hub.samplers.BeamSampler(num_beams=3))

question = "Find all employees who earn more than their manager."
result = model.generate([question], max_length=128)[0]
print(result)
```

---

## 🔬 Training Configuration

```python
# LoRA fine-tuning
model.backbone.enable_lora(rank=16)

# Optimizer
optimizer = tf.keras.optimizers.AdamW(
    learning_rate=1e-4,
    weight_decay=0.01
)

# Loss
loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

# Training
model.fit(
    train_data,
    validation_data=test_data,
    epochs=10,
    batch_size=2,
    callbacks=[EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)]
)
```

---

## 📐 Prompt Format

The model is conditioned on both the **database schema** and the **natural language question** using the following template:

```
Convert the following natural language question to SQL.
Use only the tables and columns listed in the schema below.
Schema:
{schema}
Question: {question}
SQL:
```

This schema-aware prompting allows the model to generate queries that respect the specific table and column names of a given database.

---

## 📦 Dataset

The project uses the **Spider** dataset — a large-scale, cross-domain NL-to-SQL benchmark.

| Property | Value |
|---|---|
| Total samples used | 1 000 (random seed = 1) |
| Train split | 850 samples (85 %) |
| Test split | 150 samples (15 %) |
| Schema column | Injected from `spider_train_with_schema.csv` |
| Source | [Yale LILY Lab — Spider](https://yale-lily.github.io/spider) |

---

## ⚙️ Requirements

```txt
tensorflow >= 2.16
tensorflow-text
keras-hub
pandas
jupyter
```

---

## 🗺️ Roadmap

- [ ] Evaluate using exact-match and execution accuracy (Spider metrics)
- [ ] Expand training to the full Spider dataset (~7 000 examples)
- [ ] Experiment with higher LoRA ranks (32, 64)
- [ ] Add a Gradio / Streamlit demo interface
- [ ] Export to ONNX for optimized CPU inference
- [ ] Support multi-table JOIN generation with schema linking

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgements

- [Spider Dataset](https://yale-lily.github.io/spider) — Yale LILY Lab
- [KerasHub](https://keras.io/keras_hub/) — for the T5Gemma model implementation
- [Google DeepMind](https://deepmind.google/) — for the Gemma model family
- [TensorFlow](https://tensorflow.org) — training framework

