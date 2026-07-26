# Comparative Analysis of Full Fine-Tuning, LoRA, and QLoRA

## Overview

This study investigates parameter-efficient fine-tuning (PEFT) methods for Large Language models (LLMs), with a focus on comparing:

- Full fine-tuning
- LoRA (Low Rank Adaptation of Large Language Models)
- QLoRA (Quantized Low-Rank Adaptation)

## Background

### Evolution of Parameter-Efficient Fine-Tuning

As Large Language models grew by several orders of magnitude, from millions to billions of parameters, full fine-tuning became computationally expensive. Memory consumption proves to be especially challenging for LLMs, due to the overhead caused by storing model parameters, gradients, optimizer states, and activations (E.g. GPT-3 175B requiring ~1.2 TB VRAM for fine-tuning as reported in the <a link="https://arxiv.org/pdf/2106.09685">LoRA paper<a/>). 

Early Parameter Efficient Fine-Tuning (PEFT) methods attempted to reduce the computational and memory requirements while maintaining competitive performance, including:

- Adapters
- Prefix Tuning
- Prompt Tuning

While these approaches substantially reduced the number of trainable parameters, they introduced different trade-offs in terms of architecture changes, inference overhead, or adaptation capacity. LoRA addressed many of these limitations by representing weight updates using low-rank matrices.

LoRA later introduced low-rank weight adaptation, becoming one of the most widely adopted PEFT methods due to its strong balance between efficiency and performance.

QLoRA further extended LoRA by quantizing the frozen pretrained weights from 16 bit full precision (FP-16) to 4-bit NormalFloat (NF4) precision, while training only the low-rank adapter matrices.

---

## Experimental Evaluation

Methods compared experimentally

- Full Fine-Tuning
- LoRA
- QLoRA

## Metrics

- Training Time
- GPU Memory Utilization
- Model Performance

---

## Model Performance Evaluation — RAG-Based Framework

Measuring model performance presented an additional challenge beyond simply comparing generated text. While lexical similarity metrics can compare wording, they aren't necessarily able to capture conceptual correctness, particularly for deep learning questions. At the same time, manual evaluation introduces human bias, while relying solely on an LLLM evaluator introduces systemic biases arising from the evaluator itself.

To address this, I developed a hybrid evaluation framework. A Retrieval-Augmented Generation (RAG) evaluator is constructed using the course materials as its primary knowledge base. For each generated response, the evaluator retrieves relevant course content before classifying the response as Correct, Partially Correct, or Incorrect, accompanied by an explanation. Responses classified as partially correct are then manually reviewed to determine the final judgement. This combines the consistency of an automated evaluator with human oversight for borderline cases while reducing reliance on either approach alone.

---

I also like that this connects directly to your project. Up to now, the README talks about **training** (Full FT, LoRA, QLoRA) and the planned metrics.  This section naturally explains **how those metrics are obtained**, which is an important part of the experimental methodology rather than just an implementation detail.


## Discussion and Potential Extensions

Although this project experimentally evaluates Full Fine-Tuning, LoRA, and QLoRA, the broader PEFT landscape continues to grow. Potential extensions include:

- AdaLoRA
- DoRA
- IA<sup>3</sup>


