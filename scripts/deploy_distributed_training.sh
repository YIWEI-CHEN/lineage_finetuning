#!/bin/bash

# Deploy Distributed Training Script for GLM-4.5 Air GRPO
# Based on LLaMA-Factory best practices for multi-node training

set -e

# Configuration
TRAINING_CONFIG="/workspaces/lineage_finetuning/llama-factory-config/training_configs/grpo_config.yaml"
MASTER_PORT=29500
NUM_GPUS_PER_NODE=2

# Node list (modify according to your Azure compute instances)
# Example: If you have 5 compute instances named node-0, node-1, node-2, node-3, node-4
NODES=(
    "node-0.internal"
    "node-1.internal" 
    "node-2.internal"
    "node-3.internal"
    "node-4.internal"
)

MASTER_ADDR="${NODES[0]}"
NUM_NODES=${#NODES[@]}

echo "=== GLM-4.5 Air Distributed Training Deployment ==="
echo "Nodes: ${NODES[@]}"
echo "Master: ${MASTER_ADDR}:${MASTER_PORT}"
echo "Total GPUs: $((NUM_NODES * NUM_GPUS_PER_NODE))"
echo "Config: ${TRAINING_CONFIG}"

# Function to get current node rank
get_node_rank() {
    local hostname=$(hostname)
    for i in "${!NODES[@]}"; do
        if [[ "${NODES[$i]}" == *"$hostname"* ]] || [[ "$hostname" == *"${NODES[$i]}"* ]]; then
            echo $i
            return
        fi
    done
    echo 0  # Default to rank 0 if not found
}

# Function to install dependencies
install_dependencies() {
    echo "Installing LLaMA-Factory and dependencies..."
    
    # Install LLaMA-Factory if not already installed
    if ! command -v llamafactory-cli &> /dev/null; then
        echo "Installing LLaMA-Factory..."
        pip install llamafactory[torch,metrics]
    fi
    
    # Verify installation
    llamafactory-cli --help > /dev/null
    echo "LLaMA-Factory installation verified"
}

# Function to launch training on current node
launch_training() {
    local node_rank=$(get_node_rank)
    
    echo "Starting training on node rank ${node_rank}..."
    
    # Set environment variables for distributed training
    export FORCE_TORCHRUN=1
    export NNODES=${NUM_NODES}
    export NODE_RANK=${node_rank}
    export NPROC_PER_NODE=${NUM_GPUS_PER_NODE}
    export MASTER_ADDR=${MASTER_ADDR}
    export MASTER_PORT=${MASTER_PORT}
    export CUDA_VISIBLE_DEVICES=0,1
    export NCCL_DEBUG=INFO
    export NCCL_SOCKET_IFNAME=eth0
    export PYTHONPATH="/workspaces/lineage_finetuning:$PYTHONPATH"
    
    # Launch training using LLaMA-Factory CLI
    echo "Executing: llamafactory-cli train ${TRAINING_CONFIG}"
    echo "Environment: NNODES=${NNODES}, NODE_RANK=${NODE_RANK}, MASTER_ADDR=${MASTER_ADDR}"
    
    llamafactory-cli train "${TRAINING_CONFIG}"
}

# Function to deploy to all nodes
deploy_all_nodes() {
    echo "Deploying training to all nodes..."
    
    for i in "${!NODES[@]}"; do
        local node="${NODES[$i]}"
        echo "Deploying to node ${i}: ${node}"
        
        # Copy script and config to remote node
        scp "$0" "${node}:/tmp/deploy_training.sh"
        scp "${TRAINING_CONFIG}" "${node}:/tmp/grpo_config.yaml"
        
        # Launch training on remote node
        if [ "$i" -eq 0 ]; then
            # Master node - run in foreground
            echo "Starting master node (${node}) in foreground..."
            ssh "${node}" "cd /workspaces/lineage_finetuning && chmod +x /tmp/deploy_training.sh && /tmp/deploy_training.sh --single-node"
        else
            # Worker nodes - run in background
            echo "Starting worker node (${node}) in background..."
            ssh "${node}" "cd /workspaces/lineage_finetuning && chmod +x /tmp/deploy_training.sh && nohup /tmp/deploy_training.sh --single-node > /tmp/training.log 2>&1 &"
        fi
        
        sleep 5  # Small delay between node starts
    done
}

# Function to check prerequisites
check_prerequisites() {
    echo "Checking prerequisites..."
    
    # Check if config file exists
    if [ ! -f "${TRAINING_CONFIG}" ]; then
        echo "Error: Training config file not found: ${TRAINING_CONFIG}"
        exit 1
    fi
    
    # Check GPU availability
    if ! nvidia-smi > /dev/null 2>&1; then
        echo "Error: NVIDIA GPUs not detected"
        exit 1
    fi
    
    local gpu_count=$(nvidia-smi -L | wc -l)
    if [ "$gpu_count" -lt "$NUM_GPUS_PER_NODE" ]; then
        echo "Warning: Expected ${NUM_GPUS_PER_NODE} GPUs, found ${gpu_count}"
    fi
    
    echo "Prerequisites check passed"
}

# Function to setup SSH keys for passwordless communication
setup_ssh_keys() {
    echo "Setting up SSH keys for distributed training..."
    
    # Generate SSH key if it doesn't exist
    if [ ! -f ~/.ssh/id_rsa ]; then
        ssh-keygen -t rsa -N "" -f ~/.ssh/id_rsa
    fi
    
    # Copy public key to all nodes
    for node in "${NODES[@]}"; do
        echo "Setting up SSH for ${node}..."
        ssh-copy-id -i ~/.ssh/id_rsa.pub "${node}" 2>/dev/null || true
    done
    
    echo "SSH setup completed"
}

# Main execution
main() {
    case "${1:-}" in
        "--install-deps")
            install_dependencies
            ;;
        "--setup-ssh")
            setup_ssh_keys
            ;;
        "--single-node")
            check_prerequisites
            install_dependencies
            launch_training
            ;;
        "--deploy-all")
            check_prerequisites
            setup_ssh_keys
            deploy_all_nodes
            ;;
        "--help")
            echo "Usage: $0 [OPTION]"
            echo "Options:"
            echo "  --install-deps    Install LLaMA-Factory and dependencies"
            echo "  --setup-ssh       Setup SSH keys for passwordless communication"
            echo "  --single-node     Launch training on current node only"
            echo "  --deploy-all      Deploy and start training on all nodes"
            echo "  --help            Show this help message"
            ;;
        *)
            echo "Starting distributed training setup..."
            check_prerequisites
            install_dependencies
            setup_ssh_keys
            deploy_all_nodes
            ;;
    esac
}

main "$@"