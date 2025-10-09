#!/bin/bash

# LLaMA-Factory Setup Script for GLM-4.5 Air Training
# This script sets up the LLaMA-Factory environment on all compute instances

set -e

echo "=== LLaMA-Factory Environment Setup ==="

# Check if running as root
if [ "$EUID" -eq 0 ]; then
    echo "Error: Do not run this script as root"
    exit 1
fi

# Load environment variables
if [ -f "/data/training/.env" ]; then
    source /data/training/.env
else
    echo "Environment variables file not found. Using defaults."
fi

# Default values
LLAMAFACTORY_REPO="${LLAMAFACTORY_REPO:-https://github.com/hiyouga/LLaMA-Factory.git}"
LLAMAFACTORY_BRANCH="${LLAMAFACTORY_BRANCH:-main}"
PYTHON_VERSION="3.10"

echo "Setting up LLaMA-Factory environment..."
echo "Repository: $LLAMAFACTORY_REPO"
echo "Branch: $LLAMAFACTORY_BRANCH"

# Create training directory structure
mkdir -p /data/training
mkdir -p /data/checkpoints
mkdir -p /data/datasets
mkdir -p /data/logs
mkdir -p /data/models

cd /data/training

# Install Python dependencies
echo "Installing Python and dependencies..."
sudo apt-get update
sudo apt-get install -y python3.10 python3.10-venv python3.10-dev python3-pip
sudo apt-get install -y build-essential cmake

# Create Python virtual environment
if [ ! -d "venv" ]; then
    python3.10 -m venv venv
fi

source venv/bin/activate

# Upgrade pip and install basic packages
pip install --upgrade pip setuptools wheel

# Clone LLaMA-Factory repository
if [ ! -d "LLaMA-Factory" ]; then
    echo "Cloning LLaMA-Factory repository..."
    git clone $LLAMAFACTORY_REPO
    cd LLaMA-Factory
    git checkout $LLAMAFACTORY_BRANCH
else
    echo "LLaMA-Factory already exists, updating..."
    cd LLaMA-Factory
    git pull origin $LLAMAFACTORY_BRANCH
fi

# Install LLaMA-Factory dependencies
echo "Installing LLaMA-Factory dependencies..."
pip install -e .

# Install additional dependencies for distributed training
pip install deepspeed
pip install accelerate
pip install transformers[torch]
pip install datasets
pip install tensorboard
pip install wandb
pip install peft
pip install bitsandbytes

# Install GLM-4 specific dependencies
pip install zhipuai  # For GLM API if needed
pip install sentencepiece  # For tokenization

# Verify GPU availability
echo "Verifying GPU setup..."
python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'Number of GPUs: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'GPU {i}: {torch.cuda.get_device_name(i)}')
        print(f'  Memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB')
"

# Setup distributed training configuration
echo "Setting up distributed training configuration..."
cat > /data/training/hostfile << EOF
# Hostfile for distributed training
# Format: hostname slots=gpu_count
$(hostname) slots=2
EOF

# Create training script template
cat > /data/training/train_glm45.sh << 'EOF'
#!/bin/bash

# GLM-4.5 Air Training Script with GRPO
set -e

source /data/training/venv/bin/activate
cd /data/training/LLaMA-Factory

# Training parameters
MODEL_NAME="THUDM/glm-4-9b-chat"
DATASET_NAME="custom_code_reasoning"
OUTPUT_DIR="/data/checkpoints/glm45-grpo-$(date +%Y%m%d-%H%M%S)"
LOGGING_DIR="/data/logs"

# Distributed training parameters
WORLD_SIZE=${WORLD_SIZE:-10}
NPROC_PER_NODE=${NPROC_PER_NODE:-2}
MASTER_ADDR=${MASTER_ADDR:-$(hostname -I | awk '{print $1}')}
MASTER_PORT=${MASTER_PORT:-29500}

export CUDA_VISIBLE_DEVICES=0,1

# Create output directories
mkdir -p $OUTPUT_DIR
mkdir -p $LOGGING_DIR

# Start training
python src/train_bash.py \
    --stage grpo \
    --do_train True \
    --model_name_or_path $MODEL_NAME \
    --dataset $DATASET_NAME \
    --template glm4 \
    --finetuning_type lora \
    --lora_target all \
    --output_dir $OUTPUT_DIR \
    --overwrite_cache True \
    --overwrite_output_dir True \
    --warmup_steps 100 \
    --weight_decay 0.1 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --ddp_timeout 180000000 \
    --learning_rate 1e-5 \
    --num_train_epochs 3.0 \
    --logging_steps 50 \
    --save_steps 500 \
    --plot_loss True \
    --bf16 True \
    --reward_model_type api \
    --grpo_batch_size 64 \
    --report_to tensorboard
EOF

chmod +x /data/training/train_glm45.sh

echo "LLaMA-Factory setup completed successfully!"
echo ""
echo "Next steps:"
echo "1. Copy your dataset to /data/datasets/"
echo "2. Configure the dataset in LLaMA-Factory/data/dataset_info.json"
echo "3. Run the training script: ./train_glm45.sh"
echo ""
echo "Training environment ready at: /data/training/"