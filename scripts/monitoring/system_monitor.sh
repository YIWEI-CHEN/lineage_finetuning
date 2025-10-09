#!/bin/bash

# System monitoring script for GLM-4.5 Air training
# Monitors CPU, memory, disk, and network usage during training

LOG_FILE="/data/logs/system_metrics.log"
INTERVAL=30  # seconds

echo "Starting system monitoring for GLM-4.5 Air training..."
echo "Logging to: $LOG_FILE"
echo "Interval: ${INTERVAL}s"

# Create log file with header
cat > $LOG_FILE << EOF
# GLM-4.5 Air Training System Metrics
# Started: $(date)
# Format: timestamp,cpu_usage,memory_usage,disk_usage,network_rx,network_tx,gpu_count,gpu_memory
EOF

while true; do
    # Get current timestamp
    TIMESTAMP=$(date +"%Y-%m-%d %H:%M:%S")
    
    # CPU usage (percentage)
    CPU_USAGE=$(top -bn1 | grep "Cpu(s)" | sed "s/.*, *\([0-9.]*\)%* id.*/\1/" | awk '{print 100 - $1}')
    
    # Memory usage (percentage)
    MEMORY_USAGE=$(free | grep Mem | awk '{printf("%.1f", ($3/$2) * 100.0)}')
    
    # Disk usage for /data (percentage)
    DISK_USAGE=$(df /data | tail -1 | awk '{print $5}' | sed 's/%//')
    
    # Network usage (bytes)
    NETWORK_RX=$(cat /proc/net/dev | grep eth0 | awk '{print $2}')
    NETWORK_TX=$(cat /proc/net/dev | grep eth0 | awk '{print $10}')
    
    # GPU information
    if command -v nvidia-smi &> /dev/null; then
        GPU_COUNT=$(nvidia-smi --query-gpu=count --format=csv,noheader,nounits | head -1)
        GPU_MEMORY=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd "," -)
        GPU_UTILIZATION=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | paste -sd "," -)
        GPU_TEMPERATURE=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | paste -sd "," -)
    else
        GPU_COUNT=0
        GPU_MEMORY="N/A"
        GPU_UTILIZATION="N/A"
        GPU_TEMPERATURE="N/A"
    fi
    
    # Log metrics
    echo "$TIMESTAMP,$CPU_USAGE,$MEMORY_USAGE,$DISK_USAGE,$NETWORK_RX,$NETWORK_TX,$GPU_COUNT,$GPU_MEMORY,$GPU_UTILIZATION,$GPU_TEMPERATURE" >> $LOG_FILE
    
    # Display current status
    echo "[$TIMESTAMP] CPU: ${CPU_USAGE}% | Memory: ${MEMORY_USAGE}% | Disk: ${DISK_USAGE}% | GPUs: $GPU_COUNT"
    
    sleep $INTERVAL
done