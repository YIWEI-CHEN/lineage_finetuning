#!/bin/bash

# Docker entrypoint script for GLM-4.5 Air training container
# Handles container initialization and service startup

set -e

echo "=== GLM-4.5 Air Training Container Startup ==="
echo "Container started at: $(date)"

# Function to start SSH daemon for distributed training
start_ssh() {
    echo "Starting SSH daemon for distributed training..."
    sudo service ssh start
    
    # Wait for SSH to be ready
    sleep 2
    
    # Test SSH connectivity
    if ssh -o ConnectTimeout=5 -o BatchMode=yes localhost echo "SSH OK" 2>/dev/null; then
        echo "SSH daemon started successfully"
    else
        echo "Warning: SSH daemon may not be working properly"
    fi
}

# Function to setup environment
setup_environment() {
    echo "Setting up training environment..."
    
    # Create necessary directories
    mkdir -p /home/trainer/data/{datasets,checkpoints,logs,models}
    
    # Set environment variables
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"0,1"}
    export PYTHONPATH="/home/trainer/LLaMA-Factory:$PYTHONPATH"
    
    # Activate virtual environment if it exists
    if [ -f "/home/trainer/venv/bin/activate" ]; then
        source /home/trainer/venv/bin/activate
        echo "Activated Python virtual environment"
    fi
    
    echo "Environment setup completed"
}

# Function to check GPU availability
check_gpus() {
    echo "Checking GPU availability..."
    
    if command -v nvidia-smi &> /dev/null; then
        nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
        echo "GPU check completed"
    else
        echo "Warning: nvidia-smi not available"
    fi
}

# Function to wait for other nodes (in distributed setup)
wait_for_nodes() {
    if [ -n "${WAIT_FOR_NODES:-}" ]; then
        echo "Waiting for other nodes to be ready..."
        
        IFS=',' read -ra NODES <<< "$WAIT_FOR_NODES"
        for node in "${NODES[@]}"; do
            echo "Checking connectivity to $node..."
            until nc -z "$node" 22; do
                echo "Waiting for $node to be ready..."
                sleep 5
            done
            echo "$node is ready"
        done
        
        echo "All nodes are ready"
    fi
}

# Function to start background services
start_services() {
    echo "Starting background services..."
    
    # Start TensorBoard if requested
    if [ "${START_TENSORBOARD:-}" = "true" ]; then
        nohup tensorboard --logdir=/home/trainer/data/logs --host=0.0.0.0 --port=6006 > /home/trainer/data/logs/tensorboard.log 2>&1 &
        echo "TensorBoard started on port 6006"
    fi
    
    # Start monitoring if requested
    if [ "${START_MONITORING:-}" = "true" ]; then
        nohup watch -n 10 nvidia-smi > /home/trainer/data/logs/gpu_monitor.log 2>&1 &
        echo "GPU monitoring started"
    fi
}

# Main initialization
main() {
    echo "Initializing GLM-4.5 Air training container..."
    
    # Run initialization steps
    setup_environment
    check_gpus
    start_ssh
    wait_for_nodes
    start_services
    
    echo "Container initialization completed"
    echo ""
    echo "=== Ready for Training ==="
    echo "- LLaMA-Factory: /home/trainer/LLaMA-Factory"
    echo "- Data directory: /home/trainer/data"
    echo "- SSH: Available for distributed training"
    echo "- GPUs: $(nvidia-smi -L 2>/dev/null | wc -l || echo 0) detected"
    
    if [ "${START_TENSORBOARD:-}" = "true" ]; then
        echo "- TensorBoard: http://localhost:6006"
    fi
    
    echo ""
    echo "To start training:"
    echo "  python /home/trainer/scripts/launch_training.py --config /home/trainer/config/grpo_config.yaml"
    echo ""
}

# Handle different container startup modes
case "${1:-}" in
    "train")
        main
        echo "Starting training automatically..."
        cd /home/trainer/LLaMA-Factory
        python /home/trainer/scripts/launch_training.py --config /home/trainer/config/grpo_config.yaml
        ;;
    "bash")
        main
        exec /bin/bash
        ;;
    "ssh-only")
        start_ssh
        # Keep container running
        tail -f /dev/null
        ;;
    *)
        main
        # Keep container running and execute provided command
        exec "$@"
        ;;
esac