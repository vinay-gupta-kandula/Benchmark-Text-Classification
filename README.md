# Benchmark Text Classification: Zero-Shot vs. Few-Shot vs. Fine-Tuning

## Overview

Choosing the right NLP classification technique is a balancing act between accuracy, computational cost, and development speed. This project implements and benchmarks three dominant paradigms—**Zero-Shot Learning**, **Few-Shot Prompting**, and **Full Fine-Tuning**—using the Hugging Face ecosystem (`transformers`, `datasets`, `evaluate`).

Evaluated on the **AG News** dataset, this pipeline automatically tracks and compares:

* **Performance:** Accuracy and Macro F1 scores.
* **Speed:** Median and p99 inference latency (including batch processing).
* **Resource Cost:** Peak GPU memory usage during training and inference.
* **Data Efficiency:** Performance scaling from 100 to 120,000 training examples.

## Quick Start

This project is fully containerized. You do not need to install PyTorch or manage Python environments locally—Docker handles everything.

**1. Clone the repository:**

```bash
git clone hhttps://github.com/vinay-gupta-kandula/Benchmark-Text-Classification
cd Benchmark-Text-Classification

```

**2. Run the automated pipeline:**

```bash
docker-compose up --build

```

**Hardware Auto-Detection:**
The pipeline (`src/main.py`) includes a built-in hardware detector.

* **If a GPU is detected:** It runs the full benchmark over the entire 120,000-example dataset to generate production-grade metrics.
* **If running on a CPU:** It automatically switches to a lightweight "Dev Mode," running on small data subsets so you can verify the pipeline end-to-end in minutes rather than days.

**3. View Results:**
Once the container finishes executing, it will automatically generate a highly structured `results.json` file in the `results/` directory containing all the benchmark metrics.

## Project Structure

* `src/main.py`: The core benchmarking script containing data loading, model evaluation (BART, DistilGPT2, DistilBERT), and metric aggregation.
* `Dockerfile` & `docker-compose.yml`: Containerization instructions for a reproducible environment.
* `results/results.json`: The final output schema containing all performance, latency, and memory metrics.

---

## Decision Guidelines: Which Approach Should I Use?

Based on the benchmarking data, there is no "one size fits all" solution. When approaching a new text classification problem, use the following guidelines to select your architecture:

### 1. Go with Zero-Shot Classification (`facebook/bart-large-mnli`) IF:

* **You have absolutely zero labeled training data.**
* **Your categories change frequently.** (Zero-shot relies on entailment, so you can swap out label names on the fly without retraining).
* **You need a rapid prototype.** It requires no training pipeline and zero training compute.
* *Trade-off:* It generally yields the lowest accuracy and can struggle with highly specialized or domain-specific vocabulary.

### 2. Go with Few-Shot Prompting IF:

* **You have a tiny amount of high-quality data (e.g., 5 to 20 examples).**
* **You are using a highly capable, instruction-tuned LLM** (and want to avoid the cost of training/hosting your own custom model weights).
* *Trade-off:* High inference latency and cost. Every example you pack into the prompt increases the context window, making per-document processing significantly slower and more expensive than passing text through a fine-tuned model. It is also highly sensitive to the specific examples you choose to include in the prompt.

### 3. Go with Full Fine-Tuning (`distilbert-base-uncased`) IF:

* **You have a substantial labeled dataset (1,000+ examples).** As seen in our data efficiency benchmark, fine-tuning rapidly outperforms prompting once sufficient data is introduced.
* **Maximum accuracy is your top priority.**
* **You need fast, cheap inference in production.** Once trained, a small model like DistilBERT processes documents incredibly fast (especially with batch sizes like 128), saving massive compute costs over time.
* *Trade-off:* It requires upfront GPU compute to train, and your target categories must be static. If your labels change, you have to retrain the model.