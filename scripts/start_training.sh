#!/bin/bash

# Complete training deployment script for GLM-4.5 Air with GRPO
# This script orchestrates the entire training pipeline from deployment to monitoring

set -e

echo "=== GLM-4.5 Air Complete Training Deployment ==="

# Load environment variables
if [ -f "/workspaces/lineage_finetuning/azure-infrastructure/.env" ]; then
    source /workspaces/lineage_finetuning/azure-infrastructure/.env
    echo "Loaded environment variables"
else
    echo "Warning: .env file not found, using defaults"
fi

# Configuration
WORKSPACE_DIR="/workspaces/lineage_finetuning"
SCRIPTS_DIR="$WORKSPACE_DIR/scripts"
DATA_DIR="/data"
TRAINING_DIR="$DATA_DIR/training"
LOG_DIR="$DATA_DIR/logs"

# Function to check prerequisites
check_prerequisites() {
    echo "Checking prerequisites..."
    
    # Check if we're on Azure VM
    if [ ! -d "/data" ]; then
        echo "Error: /data directory not found. This script should run on Azure compute instances."
        exit 1
    fi
    
    # Check GPU availability
    if ! nvidia-smi &> /dev/null; then
        echo "Error: NVIDIA GPUs not detected"
        exit 1
    fi
    
    # Check Python environment
    if [ ! -d "$TRAINING_DIR/venv" ]; then
        echo "Python virtual environment not found. Running setup..."
        $SCRIPTS_DIR/setup_llama_factory.sh
    fi
    
    echo "Prerequisites check passed"
}

# Function to download and preprocess datasets
setup_datasets() {
    echo "Setting up datasets..."
    
    cd $WORKSPACE_DIR
    
    # Download datasets
    if [ ! -f "$DATA_DIR/datasets/custom_code_reasoning.json" ]; then
        echo "Downloading datasets..."
        $SCRIPTS_DIR/download_datasets.sh
        
        echo "Preprocessing datasets..."
        source $TRAINING_DIR/venv/bin/activate
        python $SCRIPTS_DIR/preprocess_data.py
        
        # Copy processed dataset to training location
        cp data/processed/custom_code_reasoning.json $DATA_DIR/datasets/
    else
        echo "Dataset already prepared"
    fi
}

# Function to setup distributed training environment
setup_distributed_training() {
    echo "Setting up distributed training environment..."
    
    # Create hostfile with all nodes
    cat > $TRAINING_DIR/hostfile << EOF
# GLM-4.5 Air Training Cluster
# Generated on $(date)
EOF
    
    # Get all VM instances in the resource group
    RESOURCE_GROUP=$(az group list --query "[?contains(name, 'glm45')].name" -o tsv | head -1)
    
    if [ -n "$RESOURCE_GROUP" ]; then
        echo "Found resource group: $RESOURCE_GROUP"
        
        # Get private IPs of all VMs
        PRIVATE_IPS=$(az vm list-ip-addresses -g "$RESOURCE_GROUP" --query "[].virtualMachine.network.privateIpAddresses[0]" -o tsv)
        
        for ip in $PRIVATE_IPS; do
            echo "$ip slots=2" >> $TRAINING_DIR/hostfile
        done
        
        echo "Hostfile created with $(echo "$PRIVATE_IPS" | wc -l) nodes"
    else
        echo "Warning: Could not find Azure resource group. Using single node setup."
        echo "$(hostname -I | awk '{print $1}') slots=2" >> $TRAINING_DIR/hostfile
    fi
    
    # Setup SSH keys for passwordless communication between nodes
    if [ ! -f ~/.ssh/id_rsa ]; then
        ssh-keygen -t rsa -f ~/.ssh/id_rsa -N ""
    fi
    
    # Copy SSH key to all nodes (in production, this would be done during VM setup)
    cat ~/.ssh/id_rsa.pub >> ~/.ssh/authorized_keys
    chmod 600 ~/.ssh/authorized_keys
}

# Function to start monitoring services
start_monitoring() {
    echo "Starting monitoring services..."
    
    # Start TensorBoard
    source $TRAINING_DIR/venv/bin/activate
    
    nohup tensorboard --logdir=$LOG_DIR --host=0.0.0.0 --port=6006 > $LOG_DIR/tensorboard.log 2>&1 &
    TENSORBOARD_PID=$!
    echo $TENSORBOARD_PID > $LOG_DIR/tensorboard.pid
    echo "TensorBoard started on port 6006 (PID: $TENSORBOARD_PID)"
    
    # Start GPU monitoring
    nohup watch -n 5 nvidia-smi > $LOG_DIR/gpu_monitor.log 2>&1 &
    GPU_MONITOR_PID=$!
    echo $GPU_MONITOR_PID > $LOG_DIR/gpu_monitor.pid
    echo "GPU monitoring started (PID: $GPU_MONITOR_PID)"
    
    # Start system monitoring
    nohup $SCRIPTS_DIR/monitoring/system_monitor.sh > $LOG_DIR/system_monitor.log 2>&1 &
    SYSTEM_MONITOR_PID=$!
    echo $SYSTEM_MONITOR_PID > $LOG_DIR/system_monitor.pid
    echo "System monitoring started (PID: $SYSTEM_MONITOR_PID)"
}

# Function to start training
start_training() {
    echo "Starting GLM-4.5 Air GRPO training..."
    
    cd $TRAINING_DIR
    source venv/bin/activate
    
    # Set up environment variables for distributed training
    export MASTER_ADDR=$(head -1 hostfile | awk '{print $1}')
    export MASTER_PORT=29500
    export WORLD_SIZE=$(grep -v '^#' hostfile | wc -l)
    export NCCL_DEBUG=INFO
    
    echo "Training configuration:"
    echo "  Master: $MASTER_ADDR:$MASTER_PORT"
    echo "  World size: $WORLD_SIZE"
    echo "  Model: GLM-4.5 Air"
    echo "  Method: GRPO"
    echo "  Dataset: Custom code reasoning with traces"
    
    # Launch distributed training
    python $SCRIPTS_DIR/launch_training.py \
        --distributed \
        --config $WORKSPACE_DIR/llama-factory-config/training_configs/grpo_config.yaml \
        --master_port $MASTER_PORT
    
    echo "Training completed!"
}

# Function to collect results
collect_results() {
    echo "Collecting training results..."
    
    RESULTS_DIR="$DATA_DIR/results/$(date +%Y%m%d-%H%M%S)"
    mkdir -p $RESULTS_DIR
    
    # Copy checkpoints
    if [ -d "$DATA_DIR/checkpoints" ]; then
        cp -r $DATA_DIR/checkpoints $RESULTS_DIR/
        echo "Checkpoints copied to $RESULTS_DIR/checkpoints"
    fi
    
    # Copy logs
    if [ -d "$LOG_DIR" ]; then
        cp -r $LOG_DIR $RESULTS_DIR/
        echo "Logs copied to $RESULTS_DIR/logs"
    fi
    
    # Generate training summary
    cat > $RESULTS_DIR/training_summary.md << EOF
# GLM-4.5 Air GRPO Training Results

## Training Configuration
- **Model**: GLM-4.5 Air (THUDM/glm-4-9b-chat)
- **Method**: Group Relative Policy Optimization (GRPO)
- **Dataset**: Custom code generation with reasoning traces
- **Infrastructure**: $(grep -v '^#' $TRAINING_DIR/hostfile | wc -l) nodes with 2 H100 GPUs each
- **Training Date**: $(date)

## Results Location
- **Checkpoints**: $RESULTS_DIR/checkpoints/
- **Logs**: $RESULTS_DIR/logs/
- **Monitoring**: $RESULTS_DIR/logs/tensorboard.log

## Next Steps
1. Evaluate model performance on test datasets
2. Deploy for inference testing
3. Compare with baseline GLM-4.5 Air model
4. Document lessons learned and optimizations

EOF
    
    echo "Training summary created: $RESULTS_DIR/training_summary.md"
    echo "Results collected in: $RESULTS_DIR"
}

# Function to cleanup monitoring processes
cleanup_monitoring() {
    echo "Cleaning up monitoring processes..."
    
    if [ -f "$LOG_DIR/tensorboard.pid" ]; then
        kill $(cat $LOG_DIR/tensorboard.pid) 2>/dev/null || true
        rm $LOG_DIR/tensorboard.pid
    fi
    
    if [ -f "$LOG_DIR/gpu_monitor.pid" ]; then
        kill $(cat $LOG_DIR/gpu_monitor.pid) 2>/dev/null || true
        rm $LOG_DIR/gpu_monitor.pid
    fi
    
    if [ -f "$LOG_DIR/system_monitor.pid" ]; then
        kill $(cat $LOG_DIR/system_monitor.pid) 2>/dev/null || true
        rm $LOG_DIR/system_monitor.pid
    fi
}

# Main execution
main() {
    echo "Starting complete GLM-4.5 Air training deployment..."
    echo "Timestamp: $(date)"
    
    # Create necessary directories
    mkdir -p $DATA_DIR/{training,datasets,checkpoints,logs,results}
    
    # Run deployment steps
    check_prerequisites
    setup_datasets
    setup_distributed_training
    start_monitoring
    
    # Trap to cleanup on exit
    trap cleanup_monitoring EXIT
    
    # Start training
    start_training
    
    # Collect results
    collect_results
    
    echo ""
    echo "=== GLM-4.5 Air Training Deployment Completed ==="
    echo "Training results available at: $DATA_DIR/results/"
    echo "TensorBoard: http://$(hostname -I | awk '{print $1}'):6006"
    echo "Logs: $LOG_DIR"
    echo ""
    echo "To clean up Azure resources when done:"
    echo "cd $WORKSPACE_DIR/azure-infrastructure && azd down"
}

# Handle command line arguments
case "${1:-}" in
    "check")
        check_prerequisites
        ;;
    "setup-data")
        setup_datasets
        ;;
    "setup-distributed")
        setup_distributed_training
        ;;
    "start-monitoring")
        start_monitoring
        ;;
    "start-training")
        start_training
        ;;
    "collect-results")
        collect_results
        ;;
    "cleanup")
        cleanup_monitoring
        ;;
    *)
        main
        ;;
esac