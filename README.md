# GLM-4.5 Air Fine-tuning with GRPO - Quick Start Guide

## Overview

This project implements fine-tuning of GLM-4.5 Air using Group Relative Policy Optimization (GRPO) for code generation tasks with reasoning traces. The complete setup uses **Azure Machine Learning Compute Instances** with H100 GPUs for distributed training.

## Project Structure

```
lineage_finetuning/
├── PROJECT_PLAN.md                    # Comprehensive project plan
├── README.md                          # This file
├── azure-infrastructure/              # Azure deployment files
│   ├── azure.yaml                    # Azure Developer CLI config
│   ├── main.bicep                    # Main infrastructure template
│   ├── modules/                      # Bicep modules for compute, networking, storage
│   └── parameters/                   # Environment-specific parameters
├── llama-factory-config/             # LLaMA-Factory configuration
│   ├── model_configs/               # GLM-4.5 Air model configuration
│   ├── training_configs/            # GRPO training parameters
│   ├── dataset_info.json           # Dataset configuration
│   ├── Dockerfile                  # Training environment container
│   └── docker-compose.yml          # Container orchestration
├── scripts/                         # Deployment and utility scripts
│   ├── deploy.sh                   # Azure infrastructure deployment
│   ├── setup_llama_factory.sh     # Environment setup
│   ├── start_training.sh          # Complete training pipeline
│   ├── download_datasets.sh       # Dataset acquisition
│   ├── preprocess_data.py         # Data preprocessing
│   ├── launch_training.py         # Distributed training launcher
│   └── monitoring/                 # Monitoring and logging scripts
└── data/                           # Dataset storage and processing
    ├── DATASET_SELECTION.md       # Dataset information
    ├── raw/                        # Original dataset files
    ├── processed/                  # Preprocessed training data
    └── evaluation/                 # Evaluation datasets
```

## Quick Start

### 1. Prerequisites

- Access to Azure subscription with H100 GPU quota
- Azure Machine Learning workspace already created
- Azure CLI and Azure ML CLI extension installed
- SSH key pair generated
- Git and basic development tools

### 2. Environment Setup

```bash
# Set your Azure subscription
az login
az account set --subscription "<your-subscription-id>"

# Install Azure ML extension
az extension add -n ml

# Clone the repository
git clone https://github.com/YIWEI-CHEN/lineage_finetuning.git
cd lineage_finetuning

# Copy environment template and configure with YOUR values
cp azure-infrastructure/.env.template azure-infrastructure/.env

# Edit .env file with your specific Azure details:
# - AZURE_SUBSCRIPTION_ID
# - AZURE_RESOURCE_GROUP
# - AML_WORKSPACE_NAME
# - AZURE_LOCATION
# - SSH_PUBLIC_KEY_PATH

# Generate SSH key if needed
ssh-keygen -t rsa -b 4096 -C "your-email@example.com"
```

### 3. Deploy Azure ML Compute Instances

```bash
# Navigate to infrastructure directory
cd azure-infrastructure

# Deploy using deployment script
../scripts/deploy.sh

# Wait for deployment to complete (10-15 minutes)
```

### 4. Access and Setup Training Environment

```bash
# Option 1: Access via Azure ML Studio (Recommended)
# Visit: https://ml.azure.com
# Navigate to: Workspace → Compute → Compute instances
# Click on: glm45-h100-dev-0 → Applications → VS Code/Terminal

# Option 2: SSH Access
# Get SSH details from Azure ML Studio or CLI
ssh azureuser@<compute-instance-address> -p <port>

# Full sudo access enabled (no password required)
# Switch to root if needed: sudo -i

# Clone repository on compute instance
git clone https://github.com/YIWEI-CHEN/lineage_finetuning.git
cd lineage_finetuning

# Run setup script
./scripts/setup_llama_factory.sh

# Start distributed training
./scripts/start_training.sh
```

## Key Features

### Infrastructure
- **5 Azure ML compute instances** with 2 H100 GPUs each (10 H100s total)
- **VM Size**: Standard_NC80adis_H100_v5 (80 vCPUs, ~640GB RAM per instance)
- **Fully managed environment** with pre-installed ML frameworks
- **Integrated security** and network isolation
- **Auto-shutdown capability** for cost optimization

### Model Configuration
- **GLM-4.5 Air** (THUDM/glm-4-9b-chat) with thinking mode
- **LoRA fine-tuning** for parameter efficiency
- **Custom chat templates** for reasoning tasks
- **Optimized for code generation** with step-by-step reasoning

### Training Method
- **GRPO (Group Relative Policy Optimization)** without reward model
- **Distributed training** across 10 H100 GPUs
- **Custom datasets** with reasoning traces
- **Advanced monitoring** and checkpointing

### Datasets
- **Custom code reasoning**: Math problems → reasoning → code
- **HumanEval with reasoning**: Algorithm problems with explanations
- **GSM8K-Code**: Mathematical word problems requiring code solutions
- **Preprocessed format**: Optimized for GLM-4.5 Air thinking mode

## Monitoring and Management

### Access Training Progress

```bash
# Azure ML Studio (Recommended)
https://ml.azure.com
# Navigate to your workspace → Compute instances → Select instance

# TensorBoard (via Azure ML Studio)
# In compute instance: Applications → TensorBoard

# Or via SSH
ssh azureuser@<compute-instance-address> -p <port>
tail -f /data/logs/*.log

# System monitoring
./scripts/monitoring/training_monitor.py --action monitor
```

### Training Management

```bash
# Check training status
./scripts/monitoring/training_monitor.py --action status

# Generate progress plots
./scripts/monitoring/training_monitor.py --action plots

# Generate comprehensive report
./scripts/monitoring/training_monitor.py --action report

# List compute instances (replace with your resource group and workspace)
az ml compute list -g <your-resource-group> -w <your-aml-workspace> --query "[?contains(name, 'glm45')]" -o table
```

## Cost Management

### Estimated Costs
- **Standard_NC80adis_H100_v5**: ~$4-5 per instance hour
- **5 instances**: ~$20-25 per hour
- **Training duration**: 3-7 days typical
- **Estimated weekly cost**: ~$3,360-4,200

### Cost Optimization
```bash
# Stop instances when not training (IMPORTANT!)
az ml compute stop -n <instance-name> -g <your-resource-group> -w <your-aml-workspace>

# Stop all GLM instances (adjust pattern as needed)
for i in {0..4}; do
  az ml compute stop -n "glm45-h100-dev-$i" -g <your-resource-group> -w <your-aml-workspace>
done

# Start instances for training
az ml compute start -n <instance-name> -g <your-resource-group> -w <your-aml-workspace>

# Delete instances when project complete
az ml compute delete -n <instance-name> -g <your-resource-group> -w <your-aml-workspace> -y

# Configure auto-shutdown in Azure ML Studio
# Compute → Instance → Settings → Idle shutdown (e.g., 30 minutes)
```

### Additional Resources
See [AML_DEPLOYMENT_GUIDE.md](azure-infrastructure/AML_DEPLOYMENT_GUIDE.md) for detailed Azure ML compute instance management.

## Advanced Configuration

### Custom Dataset
```bash
# Add your dataset to data/raw/
cp your_dataset.json data/raw/

# Update dataset configuration
edit llama-factory-config/dataset_info.json

# Preprocess data
./scripts/preprocess_data.py
```

### Training Parameters
```bash
# Edit GRPO configuration
edit llama-factory-config/training_configs/grpo_config.yaml

# Adjust for your specific requirements:
# - Learning rate, batch size, epochs
# - LoRA parameters
# - GRPO-specific settings
```

### Distributed Training Customization
```bash
# Edit distributed training configuration
edit scripts/launch_training.py

# Modify for different:
# - Node counts
# - GPU configurations  
# - Network settings
```

## Troubleshooting

### Common Issues

1. **GPU not detected**: Check NVIDIA drivers and CUDA installation
2. **Out of memory**: Reduce batch size or enable gradient checkpointing
3. **Network issues**: Verify security group rules and node connectivity
4. **Training not starting**: Check dataset format and model configuration

### Debug Commands

```bash
# Check GPU status
nvidia-smi

# Verify distributed training setup
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"

# Test dataset loading
python -c "from datasets import load_dataset; ds = load_dataset('json', data_files='data/processed/custom_code_reasoning.json')"

# Check LLaMA-Factory installation
python -c "import llamafactory; print('LLaMA-Factory installed successfully')"
```

### Log Locations

- **Training logs**: `/data/logs/`
- **System metrics**: `/data/logs/system_metrics.log`
- **GPU monitoring**: `/data/logs/gpu_monitor.log`
- **Checkpoints**: `/data/checkpoints/`

## Results and Evaluation

### Expected Outcomes
- **Improved code generation** with step-by-step reasoning
- **Better problem decomposition** for complex tasks
- **Enhanced thinking process** in generated responses
- **Maintained model efficiency** through LoRA fine-tuning

### Evaluation Metrics
- **Code execution success rate**
- **Reasoning quality assessment**
- **Benchmark performance** (HumanEval, MBPP, etc.)
- **Training convergence** and stability

## Support and Documentation

- **Comprehensive plan**: See `PROJECT_PLAN.md` for detailed implementation strategy
- **Dataset information**: See `data/DATASET_SELECTION.md` for dataset details
- **Azure architecture**: Review Bicep templates in `azure-infrastructure/modules/`
- **Training configuration**: Check YAML files in `llama-factory-config/`

## License and Contributing

This project is designed for research and educational purposes. Please ensure compliance with:
- GLM-4.5 Air model license terms
- LLaMA-Factory usage guidelines
- Azure usage policies
- Dataset licensing requirements

For issues or contributions, please follow standard GitHub practices and ensure all code is well-documented and tested.

---

**Happy Training! 🚀**

This setup provides a complete, production-ready environment for fine-tuning GLM-4.5 Air with GRPO on Azure H100 infrastructure.