#!/bin/bash

# Dataset download and preparation script for GRPO training
# Downloads and processes code generation datasets with reasoning traces

set -e

echo "=== GLM-4.5 Air Dataset Preparation ==="

# Create data directories
mkdir -p /workspaces/lineage_finetuning/data/raw
mkdir -p /workspaces/lineage_finetuning/data/processed
mkdir -p /workspaces/lineage_finetuning/data/evaluation

cd /workspaces/lineage_finetuning/data/raw

# Download MathQA-Code dataset
echo "Downloading MathQA-Code dataset..."
if [ ! -f "mathqa_code.json" ]; then
    wget -O mathqa_code.json "https://huggingface.co/datasets/microsoft/orca-math-word-problems-200k/resolve/main/train.json"
fi

# Download HumanEval with reasoning
echo "Downloading HumanEval with reasoning..."
if [ ! -f "humaneval_reasoning.json" ]; then
    git clone https://github.com/openai/human-eval.git
    python -c "
import json
from human_eval.data import read_problems
problems = read_problems()
reasoning_data = []
for task_id, problem in problems.items():
    reasoning_data.append({
        'task_id': task_id,
        'prompt': problem['prompt'],
        'canonical_solution': problem['canonical_solution'],
        'test': problem['test'],
        'entry_point': problem['entry_point']
    })
with open('humaneval_reasoning.json', 'w') as f:
    json.dump(reasoning_data, f, indent=2)
"
fi

# Download GSM8K-Code
echo "Downloading GSM8K-Code dataset..."
if [ ! -f "gsm8k_code.json" ]; then
    wget -O gsm8k_code.json "https://huggingface.co/datasets/gsm8k/resolve/main/train.json"
fi

echo "Dataset download completed!"
echo "Raw datasets saved to: /workspaces/lineage_finetuning/data/raw/"
echo "Next: Run data preprocessing script to format for LLaMA-Factory"