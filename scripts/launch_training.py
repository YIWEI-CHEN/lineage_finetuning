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

def create_training_command(config: Dict[str, Any], rank: int, world_size: int) -> List[str]:
    """Create the training command with all parameters"""
    
    base_cmd = [
        sys.executable, "-m", "llamafactory.train",
        "--stage", "grpo",
        "--model_name_or_path", config.get('model_name_or_path', 'THUDM/glm-4-9b-chat'),
        "--dataset", config.get('dataset', 'custom_code_reasoning'),
        "--template", config.get('template', 'glm4'),
        "--finetuning_type", config.get('finetuning_type', 'lora'),
        "--output_dir", config.get('output_dir', '/data/checkpoints/glm45-grpo'),
        "--overwrite_output_dir", "True",
        "--per_device_train_batch_size", str(config.get('per_device_train_batch_size', 1)),
        "--gradient_accumulation_steps", str(config.get('gradient_accumulation_steps', 8)),
        "--learning_rate", str(config.get('learning_rate', 1e-5)),
        "--num_train_epochs", str(config.get('num_train_epochs', 3)),
        "--logging_steps", str(config.get('logging_steps', 50)),
        "--save_steps", str(config.get('save_steps', 500)),
        "--warmup_steps", str(config.get('warmup_steps', 100)),
        "--lora_target", config.get('lora_target', 'all'),
        "--lora_rank", str(config.get('lora_rank', 64)),
        "--lora_alpha", str(config.get('lora_alpha', 16)),
        "--lora_dropout", str(config.get('lora_dropout', 0.1)),
        "--grpo_batch_size", str(config.get('grpo_batch_size', 64)),
        "--max_new_tokens", str(config.get('max_new_tokens', 2048)),
        "--cutoff_len", str(config.get('cutoff_len', 4096)),
        "--bf16", "True",
        "--gradient_checkpointing", "True",
        "--ddp_timeout", str(config.get('ddp_timeout', 180000000)),
        "--dataloader_pin_memory", "True",
        "--remove_unused_columns", "False",
        "--report_to", "tensorboard",
        "--logging_dir", config.get('logging_dir', '/data/logs'),
        "--plot_loss", "True"
    ]
    
    # Add GRPO specific parameters
    if config.get('ppo_buffer_size'):
        base_cmd.extend(["--ppo_buffer_size", str(config['ppo_buffer_size'])])
    if config.get('ppo_epochs'):
        base_cmd.extend(["--ppo_epochs", str(config['ppo_epochs'])])
    if config.get('kl_coeff'):
        base_cmd.extend(["--kl_coeff", str(config['kl_coeff'])])
    if config.get('clip_coeff'):
        base_cmd.extend(["--clip_coeff", str(config['clip_coeff'])])
    
    return base_cmd

def launch_distributed_training(args):
    """Launch distributed training across multiple nodes"""
    
    print("=== GLM-4.5 Air Distributed GRPO Training ===")
    
    # Load configuration
    config_path = args.config or "/workspaces/lineage_finetuning/llama-factory-config/training_configs/grpo_config.yaml"
    config = load_config(config_path)
    
    # Get training environment setup
    nodes = get_node_list()
    world_size = len(nodes) * 2  # 2 GPUs per node
    master_addr = nodes[0]
    master_port = args.master_port or 29500
    
    print(f"Training configuration:")
    print(f"  Nodes: {nodes}")
    print(f"  World size: {world_size}")
    print(f"  Master: {master_addr}:{master_port}")
    print(f"  Config: {config_path}")
    
    # Setup environment for current node
    current_node = os.environ.get('HOSTNAME', 'localhost')
    node_rank = nodes.index(current_node) if current_node in nodes else 0
    
    # Launch training processes for this node
    processes = []
    
    for local_rank in range(2):  # 2 GPUs per node
        global_rank = node_rank * 2 + local_rank
        
        # Setup environment
        setup_distributed_environment(global_rank, world_size, master_addr, master_port)
        
        # Create training command
        cmd = create_training_command(config, global_rank, world_size)
        
        print(f"Starting training process for rank {global_rank} (local rank {local_rank})")
        print(f"Command: {' '.join(cmd)}")
        
        # Start process
        process = subprocess.Popen(
            cmd,
            cwd="/data/training/LLaMA-Factory",
            env=os.environ.copy()
        )
        processes.append(process)
        
        # Small delay between process starts
        time.sleep(2)
    
    # Wait for all processes to complete
    print("Waiting for training processes to complete...")
    
    try:
        for i, process in enumerate(processes):
            return_code = process.wait()
            if return_code != 0:
                print(f"Process {i} failed with return code {return_code}")
            else:
                print(f"Process {i} completed successfully")
                
    except KeyboardInterrupt:
        print("Training interrupted by user")
        for process in processes:
            process.terminate()
        sys.exit(1)
    
    print("Distributed training completed!")

def launch_single_node_training(args):
    """Launch single-node training for testing"""
    
    print("=== Single Node GRPO Training ===")
    
    # Load configuration
    config_path = args.config or "/workspaces/lineage_finetuning/llama-factory-config/training_configs/grpo_config.yaml"
    config = load_config(config_path)
    
    # Simple single-node setup
    os.environ['CUDA_VISIBLE_DEVICES'] = '0,1'
    
    # Create training command
    cmd = [
        sys.executable, "-m", "llamafactory.train",
        "--config_file", config_path
    ]
    
    print(f"Starting single-node training...")
    print(f"Command: {' '.join(cmd)}")
    
    # Start training
    process = subprocess.run(
        cmd,
        cwd="/data/training/LLaMA-Factory"
    )
    
    if process.returncode == 0:
        print("Training completed successfully!")
    else:
        print(f"Training failed with return code {process.returncode}")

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