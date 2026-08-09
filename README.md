# Comparative Analysis of Full Fine-Tuning, LoRA, and QLoRA

## Overview

This study investigates parameter-efficient fine-tuning (PEFT) methods for Large Language models (LLMs), with a focus on comparing:

- Full fine-tuning
- LoRA (Low Rank Adaptation of Large Language Models)
- QLoRA (Quantized Low-Rank Adaptation)

## Background

### Evolution of Parameter-Efficient Fine-Tuning

As Large Language models grew by several orders of magnitude, from millions to billions of parameters, full fine-tuning became computationally expensive. Memory consumption proves to be especially challenging for LLMs, due to the overhead caused by storing model parameters, gradients, optimizer states, and activations (E.g. GPT-3 175B requiring ~1.2 TB VRAM for fine-tuning as reported in the [LoRA paper](https://arxiv.org/pdf/2106.09685)). 

Early Parameter Efficient Fine-Tuning (PEFT) methods attempted to reduce the computational and memory requirements while maintaining competitive performance, including:

- Adapters
- Prefix Tuning
- Prompt Tuning

While these approaches substantially reduced the number of trainable parameters, they introduced different trade-offs in terms of architecture changes, inference overhead, or adaptation capacity. LoRA addressed many of these limitations by representing weight updates using low-rank matrices.

LoRA later introduced low-rank weight adaptation, becoming one of the most widely adopted PEFT methods due to its strong balance between efficiency and performance.

QLoRA further extended LoRA by quantizing the frozen pretrained weights from 16 bit full precision (FP-16) to 4-bit NormalFloat (NF4) precision, while training only the low-rank adapter matrices.

---

## Repository Structure

```text
DS677_PROJECT/
├── evaluation/
│   ├── ingestion/              # Textbook ingestion, embeddings, and vector store
│   ├── llm_client.py           # Local LLM interface
│   ├── qdrant.py               # Vector database interface
│   ├── retrieval.py            # RAG retrieval pipeline
│   ├── generate_qa_dataset.ipynb
│   └── evaluate_test.ipynb
│
├── training/
│   ├── outputs/                # Saved model checkpoints and training logs
│   │   ├── param_0.5B/
│   │   └── param_1.5B/
│   ├── training_experiments.ipynb
│   └── lm_studio_qlora_logs.txt
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Experimental Evaluation

### Base Model

All fine-tuning experiments use models from the Qwen2.5 family. Keeping the
underlying model architecture consistent allows differences in training behavior,
resource utilization, and model performance to be attributed more directly to the
fine-tuning method rather than differences between model families.

Experiments were designed across three parameter scales:

- Qwen2.5-0.5B
- Qwen2.5-1.5B
- Qwen2.5-3B

The 0.5B and 1.5B models were successfully used for training experiments.
Experiments with the 3B model were attempted but could not be completed within
the available hardware constraints.

### Compared Fine-Tuning Methods

For each feasible parameter scale, the following approaches were compared:

- Full Fine-Tuning
- LoRA
- QLoRA

### Evaluation Metrics

The fine-tuning approaches were compared across four primary dimensions:

- Training and validation loss
- Training time
- Peak GPU memory utilization
- Held-out model performance

Together, these metrics evaluate both model behavior and the computational
trade-offs associated with each fine-tuning approach.

### Model Performance Evaluation — RAG-Based Framework

Held-out model responses were evaluated using a Retrieval-Augmented Generation
(RAG) framework. The evaluator retrieves relevant course material to provide
reference context before judging the generated response.

The LLM used as the evaluator was:

- `deepseek/deepseek-r1-0528-qwen3-8b`

For the final quantitative evaluation, responses were classified as either
Correct or Incorrect. This binary classification provides a consistent metric
across Full Fine-Tuning, LoRA, and QLoRA.

The binary metric does not capture degrees of correctness. Qualitative inspection
was therefore also used to examine cases in which a response contained relevant
or partially correct concepts but was classified as incorrect.


---

## Results

The experiments demonstrate different trade-offs between optimization behavior,
computational efficiency, and held-out performance across the three fine-tuning
approaches.

For the 0.5B model, training produced the following metrics:

| Method  | Training time | Peak GPU memory |
| ------- | ------------: | --------------: |
| Full FT |      **6:52** |     **4.49 GB** |
| LoRA    |      **5:14** |     **1.51 GB** |
| QLoRA   |     **12:53** |     **1.33 GB** |

Held-out evaluation produced the following binary accuracy:

| Method  | Correct | Incorrect | Accuracy |
|---------|---------|-----------|----------|
| Full FT | 0/60    |   60/60   |   0.00%  |
| LoRA    | 20/60   |   40/60   |   33.33% |
| QLoRA   | 17/60   |   43/60   |   28.33% |


LoRA achieved the highest measured held-out accuracy under the binary evaluation
metric, followed closely by QLoRA. Full fine-tuning performed substantially worse
on the held-out questions despite its training and validation behavior.

Qualitative inspection revealed an additional distinction not represented by the
binary metric. Many QLoRA responses remained relevant to the question and
demonstrated partial conceptual understanding even when classified as incorrect.
In contrast, failures from the fully fine-tuned model were frequently unrelated
to the question. Therefore, binary accuracy should be interpreted as a strict
correctness measure rather than a complete characterization of response quality.


## Limitations and Potential Extensions

### Evaluation Granularity

The final held-out evaluation used a binary Correct/Incorrect classification.
While this provides a consistent quantitative metric across all fine-tuning
methods, it does not distinguish partially correct responses from fundamentally
incorrect or unrelated responses.

A more comprehensive evaluation could use a three-level rubric:

- Correct
- Partially Correct
- Incorrect

A hybrid evaluation procedure could combine the RAG-based LLM evaluator with
manual review of borderline responses. This would preserve automated evaluation
at scale while allowing partial conceptual understanding and evaluator uncertainty
to be analyzed separately.

### Parameter Scaling

Experiments were designed for Qwen2.5 models at 0.5B, 1.5B, and 3B parameters.
The 3B experiments could not be completed within the available computational
resources. Extending the experiments to larger parameter scales would provide
additional evidence about how the relative memory and training-time advantages
of LoRA and QLoRA change as model size increases.

Additional parameter scales would also help determine whether differences observed
at 0.5B and 1.5B persist as the underlying model capacity increases.

### Training Duration and Hyperparameters

Further experiments could investigate whether the observed behavior changes under
longer training schedules and systematic hyperparameter tuning. In particular,
LoRA rank, LoRA scaling, learning rate, quantization configuration, and number of
training epochs could be varied independently.

This would help separate limitations of a particular training configuration from
differences inherent to the fine-tuning methods themselves.

### Additional PEFT Methods

The comparison could also be extended to other parameter-efficient adaptation
methods, including:

- AdaLoRA
- DoRA
- IA3


