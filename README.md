# Comparative Analysis of Full Fine-Tuning, LoRA, and QLoRA

## Overview

This project investigates parameter-efficient fine-tuning (PEFT) methods for Large Language Models (LLMs), with a focus on comparing:

- Full Fine-Tuning
- LoRA (Low-Rank Adaptation)
- QLoRA (Quantized Low-Rank Adaptation)

The experiments compare training behavior, GPU memory utilization, training time, and held-out response quality across multiple model sizes from the Qwen2.5 family.

<p align="center">
  <img src="figures/heldout_evaluation.png"
       alt="Held-out response quality across fine-tuning methods and model scales"
       width="850">
</p>

## Background

### Evolution of Parameter-Efficient Fine-Tuning

As Large Language Models grew from millions to billions of parameters, full fine-tuning became increasingly computationally expensive. Memory consumption is especially challenging because training requires storage not only for model parameters, but also gradients, optimizer states, and intermediate activations. For example, the [LoRA paper](https://arxiv.org/pdf/2106.09685) estimates that fine-tuning GPT-3 175B with Adam requires approximately 1.2 TB of VRAM.

Parameter-Efficient Fine-Tuning (PEFT) methods attempt to reduce these computational and memory requirements while maintaining competitive model performance. Earlier approaches include:

- Adapters
- Prefix Tuning
- Prompt Tuning

While these approaches substantially reduce the number of trainable parameters, they introduce different trade-offs involving architectural changes, inference overhead, optimization, or adaptation capacity.

LoRA addresses this problem by freezing the pretrained model parameters and representing the learned weight update using trainable low-rank matrices. This substantially reduces the number of parameters that must be optimized during fine-tuning.

QLoRA extends LoRA by additionally quantizing the frozen pretrained model weights to 4-bit NormalFloat (NF4) precision while training the low-rank adapters. This further reduces the memory required to adapt larger models.

---

## Repository Structure

```text
peft-lora-analysis/
├── evaluation/
│   ├── ingestion/              # Textbook ingestion, embeddings, and vector store
│   ├── llm_client.py           # Local LLM interface
│   ├── qdrant.py               # Vector database interface
│   ├── retrieval.py            # RAG retrieval pipeline
│   ├── generate_qa_dataset.ipynb
│   └── evaluate_test.ipynb
├── figures/
│   ├── heldout_evaluation.png
│   ├── peak_gpu_memory.png
│   ├── training_dynamics.png
│   └── training_time.png
│
├── training/
│   ├── outputs/                # Original experimental outputs
│   ├── outputs_v2/             # Revised experimental outputs
│   │   ├── param_0.5B/
│   │   ├── param_1.5B/
│   │   └── param_3B/
│   ├── training_experiments.ipynb
│   └── training_analytics.ipynb
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Experimental Evaluation

### Base Models

All fine-tuning experiments use models from the Qwen2.5 family. Keeping the underlying model family consistent allows differences in training behavior, resource utilization, and held-out performance to be attributed more directly to model scale and fine-tuning method.

Experiments were conducted across three parameter scales:

- Qwen2.5-0.5B
- Qwen2.5-1.5B
- Qwen2.5-3B

The revised experiments were conducted on an NVIDIA RTX 5070 Ti with 16 GB of VRAM.

The methods evaluated at each scale were:

| Model Size | Full FT | LoRA | QLoRA |
|------------|---------|------|-------|
|    0.5B    |    ✓    | ✓   | ✓     |
|    1.5B    |    —    | ✓    | ✓    |
|     3B     |    —    | —    | ✓     |

The smaller 0.5B model permits a direct comparison between Full Fine-Tuning, LoRA, and QLoRA. Larger parameter scales focus on parameter-efficient methods because of their substantially lower memory requirements.

### Fine-Tuning Configuration

All revised experiments were trained for one epoch with a batch size of 1 and gradient accumulation over 4 steps.

For the 0.5B experiments:

- Full Fine-Tuning learning rate: `5e-5`
- LoRA learning rate: `1e-4`
- QLoRA learning rate: `1e-4`

For the 1.5B experiments:

- LoRA learning rate: `1e-4`
- QLoRA learning rate: `1e-4`

For the 3B QLoRA experiment:

- QLoRA learning rate: `5e-4`

LoRA and QLoRA use rank `r = 8`, scaling parameter `alpha = 8`, and apply low-rank adaptation to the attention `q_proj` and `v_proj` modules.

QLoRA uses 4-bit NF4 quantization with double quantization and bfloat16 computation.

---

## Evaluation Metrics

The fine-tuning approaches are compared across four primary dimensions:

- Training and validation loss
- Training time
- Peak GPU memory utilization
- Held-out response quality

Together, these metrics evaluate both model behavior and the computational trade-offs associated with each fine-tuning approach.

### RAG-Based Held-Out Evaluation

Model responses are evaluated across 60 conceptual deep-learning questions using a Retrieval-Augmented Generation (RAG) framework. For each held-out question, the evaluator receives:

1. The question
2. The fine-tuned model's generated answer
3. A reference answer
4. Relevant textbook context retrieved by the RAG system

The LLM used as the evaluator is:

- `deepseek/deepseek-r1-0528-qwen3-8b`

Each generated response is independently scored across three dimensions:

|   Dimension  | Range |                             Description                          |
|--------------|-------|------------------------------------------------------------------|
| Accuracy     | 0–2   | Conceptual and mathematical correctness                          |
| Completeness | 0–2   | Coverage of the important concepts needed to answer the question |
| Relevance    | 0–2   | How directly the response addresses the question                 |

The three dimensions are summed to produce an overall answer-quality score ranging from 0 to 6.

For visualization, each metric is normalized to a percentage of its maximum possible score.

---

## Results

### Training and Validation Loss

The revised experiments produced the following final validation losses:

| Model Size | Method  | Final Validation Loss |
|-----------:|---------|----------------------:|
|    0.5B    | Full FT |         2.241         |
|    0.5B    | LoRA    |         2.369         |
|    0.5B    | QLoRA   |         2.595         |
|    1.5B    | LoRA    |         2.108         |
|    1.5B    | QLoRA   |         2.200         |
|     3B     | QLoRA   |         1.842         |

<p align="center">
  <img src="figures/training_dynamics.png"
       alt="Training dynamics across fine-tuning methods"
       width="850">
</p>

For the 0.5B model, Full Fine-Tuning achieved the lowest validation loss, followed by LoRA and QLoRA.

However, as shown by the held-out evaluation, this lower validation loss did not translate into substantially higher response quality compared with LoRA and QLoRA.

Across the QLoRA experiments, validation loss decreased as model size increased from 0.5B to 1.5B to 3B.

### Training Time

Measured training times were:

| Model Size | Method  | Training Time |
|-----------:|---------|--------------:|
|    0.5B    | Full FT |     0:53      |
|    0.5B    | LoRA    |     0:33      |
|    0.5B    | QLoRA   |     1:14      |
|    1.5B    | LoRA    |     0:38      |
|    1.5B    | QLoRA   |     1:25      |
|     3B     | QLoRA   |     1:51      |

<p align="center">
  <img src="figures/training_time.png"
       alt="Training time across fine-tuning methods"
       width="750">
</p>

At both 0.5B and 1.5B, LoRA trained faster than QLoRA. Although QLoRA reduces memory consumption through quantization, this does not necessarily translate into faster training because quantized weights introduce additional computational overhead.

### Peak GPU Memory

Measured peak GPU memory utilization was:

| Model Size | Method  | Peak GPU Memory |
|-----------:|---------|----------------:|
| 0.5B       | Full FT |     5.48 GB     |
| 0.5B       | LoRA    |     2.54 GB     |
| 0.5B       | QLoRA   |     2.34 GB     |
| 1.5B       | LoRA    |     4.76 GB     |
| 1.5B       | QLoRA   |     3.38 GB     |
| 3B         | QLoRA   |     5.01 GB     |

<p align="center">
  <img src="figures/peak_gpu_memory.png"
       alt="Peak GPU memory utilization across fine-tuning methods"
       width="750">
</p>

At 0.5B, both LoRA and QLoRA substantially reduced peak GPU memory relative to Full Fine-Tuning.

QLoRA also used less peak GPU memory than LoRA at both parameter scales where the two methods were directly compared.

The reduced memory requirement allowed QLoRA to be extended to the 3B model while remaining within the available GPU memory.

### Held-Out Response Evaluation

Normalized held-out evaluation scores were:

| Model Size | Method  | Accuracy | Completeness | Relevance | Overall Quality |
|-----------:|---------|---------:|-------------:|----------:|----------------:|
|    0.5B    | Full FT |   37.0%  |    41.7%     |   91.7%   |      56.8%      |
|    0.5B    |  LoRA   |   43.5%  |    38.0%     |   96.3%   |      59.3%      |
|    0.5B    |  QLoRA  |   43.5%  |    40.7%     |   94.4%   |      59.6%      |
|    1.5B    |  LoRA   |   58.3%  |    46.3%     |   97.2%   |      67.3%      |
|    1.5B    |  QLoRA  |   65.7%  |    45.4%     |   96.3%   |      69.1%      |
|     3B     |  QLoRA  |   70.4%  |    48.1%     |   100.0%  |      72.8%      |

The corrected 0.5B experiment produces a substantially different comparison from the original experimental run. Full Fine-Tuning, LoRA, and QLoRA achieve relatively similar overall held-out quality, with LoRA and QLoRA providing slightly higher measured overall quality while requiring substantially less GPU memory. Overall, the PEFT methods that were used preserved comparable task performance while achieving substantially better resource efficiency.

The QLoRA experiments also show a consistent increase in held-out performance with model scale. Overall normalized quality increased from approximately 59.6% at 0.5B to 69.1% at 1.5B and 72.8% at 3B. Accuracy similarly increased from approximately 43.5% to 65.7% and 70.4%.

These results suggest that increased underlying model capacity substantially improves the quality of the generated conceptual answers under the experimental configuration used here.

---

## Key Observations

The revised experiments demonstrate several trade-offs between the fine-tuning methods:

- **LoRA substantially reduces memory requirements compared with Full Fine-Tuning.**
- **QLoRA provides an additional reduction in memory usage compared with LoRA** at the same model scale.
- **QLoRA is not necessarily faster than LoRA.** The memory savings from 4-bit quantization come with additional quantization/dequantization overhead during computation.
- **Full Fine-Tuning, LoRA, and QLoRA produced comparable overall held-out quality at 0.5B** after correcting the Full Fine-Tuning training configuration.
- **Held-out performance increased with model size.** QLoRA produced progressively higher accuracy and overall quality at 0.5B, 1.5B, and 3B.
- **Parameter-efficient methods enabled experiments at larger model scales** without requiring the memory needed for Full Fine-Tuning.

---

## Limitations and Potential Extensions

### Evaluation Dataset Size

The held-out evaluation set is relatively small. Consequently, modest differences between fine-tuning methods should not be interpreted as strong evidence that one method universally outperforms another.

A larger evaluation dataset would provide a more reliable estimate of differences between methods.

### LLM-Based Evaluation

The evaluation framework relies on an LLM judge rather than human annotation. Although the evaluator is provided with both a reference answer and retrieved textbook context, LLM-based judgments may still contain inconsistencies or biases.

Future evaluation could combine the automated RAG-based evaluator with manual review or multiple independent evaluators.

### Evaluation Granularity

Accuracy, completeness, and relevance provide more information than a binary Correct/Incorrect classification, but each dimension remains an ordinal 0–2 judgment.

Future work could investigate alternative evaluation procedures, including more granular scoring rubrics or task-specific metrics.

### Incomplete Method × Model-Size Matrix

Not every fine-tuning method was evaluated at every parameter scale. Full Fine-Tuning was evaluated at 0.5B, LoRA at 0.5B and 1.5B, and QLoRA at all three model sizes.

Consequently, the 3B results demonstrate QLoRA scaling behavior but do not provide a direct 3B comparison against Full Fine-Tuning or LoRA.

### Hyperparameter Sensitivity

The methods do not necessarily share the same optimal hyperparameters. Learning rate, LoRA rank, LoRA scaling, target modules, quantization configuration, and training duration may all affect the observed results.

Further experiments could perform systematic hyperparameter searches for each fine-tuning method before comparing their final performance.

### Additional PEFT Methods

The comparison could also be extended to other parameter-efficient adaptation methods, including:

- AdaLoRA
- DoRA
- IA3