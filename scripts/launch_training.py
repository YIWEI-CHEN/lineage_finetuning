#!/usr/bin/env python3
"""
Distributed training launcher for GLM-4.5 Air with GRPO
Handles multi-node, multi-GPU distributed training coordination
"""

import os
import sys
import subprocess
import argparse
import json
import yaml
import time
from pathlib import Path
from typing import List, Dict, Any

def load_config(config_path: str) -> Dict[str, Any]:
    """Load YAML configuration file"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def setup_distributed_environment(rank: int, world_size: int, master_addr: str, master_port: int):
    """Set up environment variables for distributed training"""
    
    os.environ['RANK'] = str(rank)
    os.environ['LOCAL_RANK'] = str(rank % 2)  # 2 GPUs per node
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['MASTER_ADDR'] = master_addr
    os.environ['MASTER_PORT'] = str(master_port)
    os.environ['NCCL_DEBUG'] = 'INFO'
    os.environ['NCCL_SOCKET_IFNAME'] = 'eth0'
    os.environ['CUDA_VISIBLE_DEVICES'] = f"{rank % 2}"

def get_node_list() -> List[str]:
    """Get list of compute nodes from hostfile or environment"""
    
    hostfile_path = "/data/training/hostfile"
    if os.path.exists(hostfile_path):
        with open(hostfile_path, 'r') as f:
            nodes = []
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    node = line.split()[0]
                    nodes.append(node)
            return nodes
    
    # Fallback to environment or default
    nodes_str = os.environ.get('TRAINING_NODES', 'localhost')
    return nodes_str.split(',')

def create_training_command(config_path: str) -> List[str]:
    """Create the training command using config file (recommended approach)"""
    
    # Use the recommended llamafactory-cli with config file approach
    cmd = [
        "llamafactory-cli", "train", config_path
    ]
    
    return cmd

def launch_distributed_training(args):
    """Launch distributed training using LLaMA-Factory's recommended approach"""
    
    print("=== GLM-4.5 Air Distributed GRPO Training ===")
    
    # Configuration path
    config_path = args.config or "/workspaces/lineage_finetuning/llama-factory-config/training_configs/grpo_config.yaml"
    
    # Get training environment setup from args or environment
    nodes = args.nodes.split(',') if args.nodes else get_node_list()
    world_size = len(nodes) * 2  # 2 GPUs per node
    master_addr = nodes[0]
    master_port = args.master_port or 29500
    
    print(f"Training configuration:")
    print(f"  Nodes: {nodes}")
    print(f"  World size: {world_size}")
    print(f"  Master: {master_addr}:{master_port}")
    print(f"  Config: {config_path}")
    
    # Get current node information
    current_node = os.environ.get('HOSTNAME', 'localhost')
    try:
        node_rank = nodes.index(current_node)
    except ValueError:
        print(f"Warning: Current node {current_node} not found in node list. Using rank 0.")
        node_rank = 0
    
    # Set up environment variables for distributed training
    # LLaMA-Factory uses these environment variables for coordination
    env = os.environ.copy()
    env.update({
        'FORCE_TORCHRUN': '1',  # Enable distributed training
        'NNODES': str(len(nodes)),
        'NODE_RANK': str(node_rank),
        'NPROC_PER_NODE': '2',  # 2 GPUs per node
        'MASTER_ADDR': master_addr,
        'MASTER_PORT': str(master_port),
        'CUDA_VISIBLE_DEVICES': '0,1',
        'NCCL_DEBUG': 'INFO',
        'NCCL_SOCKET_IFNAME': 'eth0'
    })
    
    # Create training command
    cmd = create_training_command(config_path)
    
    print(f"Starting distributed training on node {node_rank}...")
    print(f"Command: {' '.join(cmd)}")
    print(f"Environment variables: NNODES={env['NNODES']}, NODE_RANK={env['NODE_RANK']}, MASTER_ADDR={env['MASTER_ADDR']}")
    
    # Start training process
    try:
        process = subprocess.run(
            cmd,
            env=env,
            cwd="/workspaces/lineage_finetuning"
        )
        
        if process.returncode == 0:
            print("Training completed successfully!")
        else:
            print(f"Training failed with return code {process.returncode}")
            
    except KeyboardInterrupt:
        print("Training interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"Training failed with error: {e}")
        sys.exit(1)

def launch_single_node_training(args):
    """Launch single-node training for testing"""
    
    print("=== Single Node GRPO Training ===")
    
    # Configuration path
    config_path = args.config or "/workspaces/lineage_finetuning/llama-factory-config/training_configs/grpo_config.yaml"
    
    # Set up environment for single node training
    env = os.environ.copy()
    env.update({
        'CUDA_VISIBLE_DEVICES': '0,1'
    })
    
    # Create training command
    cmd = create_training_command(config_path)
    
    print(f"Starting single-node training...")
    print(f"Command: {' '.join(cmd)}")
    
    # Start training
    try:
        process = subprocess.run(
            cmd,
            env=env,
            cwd="/workspaces/lineage_finetuning"
        )
        
        if process.returncode == 0:
            print("Training completed successfully!")
        else:
            print(f"Training failed with return code {process.returncode}")
            
    except Exception as e:
        print(f"Training failed with error: {e}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="GLM-4.5 Air GRPO Distributed Training Launcher")
    parser.add_argument("--config", type=str, help="Path to training configuration file")
    parser.add_argument("--distributed", action="store_true", help="Enable distributed training")
    parser.add_argument("--master_port", type=int, default=29500, help="Master port for distributed training")
    parser.add_argument("--nodes", type=str, help="Comma-separated list of node hostnames")
    
    args = parser.parse_args()
    
    # Set up nodes if provided
    if args.nodes:
        os.environ['TRAINING_NODES'] = args.nodes
    
    # Launch training
    if args.distributed:
        launch_distributed_training(args)
    else:
        launch_single_node_training(args)

if __name__ == "__main__":
    main()