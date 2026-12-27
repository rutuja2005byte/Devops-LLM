# DevOps LLM — Fine-Tuning

A domain-specific Large Language Model fine-tuned on DevOps
concepts using QLoRA and Qwen2.5-1.5B-Instruct.

The model is designed to assist with Docker, Kubernetes,
CI/CD pipelines, infrastructure management, and DevOps troubleshooting.

[Hugging Face Model](https://huggingface.co/rutuja2005byte/Fine-tuning)

## Features

- Domain-specific instruction fine-tuning
- Parameter-efficient training using QLoRA
- 4-bit model quantization
- Base vs. fine-tuned model evaluation
- Interactive model inference
- FastAPI integration
- Hugging Face model publication

## Model Specifications

| Parameter | Details |
|---|---|
| Base Model | Qwen2.5-1.5B-Instruct |
| Parameters | 1.5 Billion |
| Fine-Tuning | QLoRA |
| Framework | PyTorch |
| Training Platform | Kaggle GPU |
| Task | Text Generation |

## Model Evaluation

The base model and fine-tuned model are evaluated on DevOps
questions using technical correctness, command accuracy,
safety, and response clarity.

![Model Evaluation](assets/img1.webp)

## Live Inference

The fine-tuned model generates contextual responses to DevOps
questions, including Kubernetes troubleshooting, Docker,
and CI/CD workflows.

![Live Inference](assets/img2.webp)

## Tech Stack

- Python
- PyTorch
- Hugging Face Transformers
- PEFT
- BitsAndBytes
- FastAPI
- Kaggle
- Docker

## Training Workflow

```text
Dataset Preparation
        ↓
Tokenization
        ↓
QLoRA Fine-Tuning
        ↓
Model Evaluation
        ↓
Inference
        ↓
Hugging Face Publication
```

## Project Structure

```text
Fine-Tune-/
├── assets/
│   ├── img1.png
│   ├── img2.png
│   └── img3.png
├── data/
├── results/
├── prepare_data.py
├── common.py
├── train.py
├── evaluate.py
├── inference.py
├── app.py
├── Dockerfile
└── requirements.txt
```

## Hugging Face Model

The fine-tuned LoRA adapter and tokenizer are published
on Hugging Face for reusable inference and integration.

![Hugging Face Model](assets/img3.webp)

[Access the Model](https://huggingface.co/rutuja2005byte/Fine-tuning)

## Limitations

The model is trained on a small specialized dataset for
educational purposes. Generated responses should be verified
before production use.