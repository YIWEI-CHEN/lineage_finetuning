#!/usr/bin/env python3
"""
Training progress monitor for GLM-4.5 Air GRPO training
Monitors training logs, metrics, and generates progress reports
"""

import os
import time
import json
import re
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional
import argparse

class TrainingMonitor:
    def __init__(self, log_dir: str = "/data/logs", checkpoint_dir: str = "/data/checkpoints"):
        self.log_dir = Path(log_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.metrics = {
            'train_loss': [],
            'eval_loss': [],
            'learning_rate': [],
            'grad_norm': [],
            'kl_divergence': [],
            'reward': [],
            'step': [],
            'epoch': [],
            'timestamp': []
        }
        
    def parse_training_logs(self) -> Dict:
        """Parse training logs to extract metrics"""
        
        log_files = list(self.log_dir.glob("*.log"))
        if not log_files:
            return {}
            
        latest_log = max(log_files, key=lambda f: f.stat().st_mtime)
        
        with open(latest_log, 'r') as f:
            content = f.read()
            
        # Regex patterns for different metrics
        patterns = {
            'train_loss': r"'train_loss': ([\d.]+)",
            'eval_loss': r"'eval_loss': ([\d.]+)", 
            'learning_rate': r"'learning_rate': ([\d.e-]+)",
            'grad_norm': r"'grad_norm': ([\d.]+)",
            'step': r"'step': (\d+)",
            'epoch': r"'epoch': ([\d.]+)"
        }
        
        metrics = {}
        for metric, pattern in patterns.items():
            matches = re.findall(pattern, content)
            if matches:
                metrics[metric] = [float(x) for x in matches]
                
        return metrics
    
    def parse_tensorboard_logs(self) -> Dict:
        """Parse TensorBoard logs for additional metrics"""
        
        # This would parse TensorBoard event files
        # For now, return empty dict
        return {}
    
    def generate_progress_plots(self, output_dir: str = "/data/logs/plots"):
        """Generate training progress plots"""
        
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        metrics = self.parse_training_logs()
        
        if not metrics:
            print("No metrics found to plot")
            return
            
        # Training loss plot
        if 'train_loss' in metrics and metrics['train_loss']:
            plt.figure(figsize=(10, 6))
            plt.plot(metrics['train_loss'])
            plt.title('Training Loss - GLM-4.5 Air GRPO')
            plt.xlabel('Step')
            plt.ylabel('Loss')
            plt.grid(True)
            plt.savefig(output_dir / 'training_loss.png')
            plt.close()
            
        # Learning rate plot
        if 'learning_rate' in metrics and metrics['learning_rate']:
            plt.figure(figsize=(10, 6))
            plt.plot(metrics['learning_rate'])
            plt.title('Learning Rate Schedule - GLM-4.5 Air GRPO')
            plt.xlabel('Step')
            plt.ylabel('Learning Rate')
            plt.grid(True)
            plt.savefig(output_dir / 'learning_rate.png')
            plt.close()
            
        # Combined metrics plot
        if len(metrics) > 0:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle('GLM-4.5 Air GRPO Training Metrics')
            
            if 'train_loss' in metrics:
                axes[0, 0].plot(metrics['train_loss'])
                axes[0, 0].set_title('Training Loss')
                axes[0, 0].grid(True)
                
            if 'eval_loss' in metrics:
                axes[0, 1].plot(metrics['eval_loss'])
                axes[0, 1].set_title('Evaluation Loss')
                axes[0, 1].grid(True)
                
            if 'learning_rate' in metrics:
                axes[1, 0].plot(metrics['learning_rate'])
                axes[1, 0].set_title('Learning Rate')
                axes[1, 0].grid(True)
                
            if 'grad_norm' in metrics:
                axes[1, 1].plot(metrics['grad_norm'])
                axes[1, 1].set_title('Gradient Norm')
                axes[1, 1].grid(True)
                
            plt.tight_layout()
            plt.savefig(output_dir / 'combined_metrics.png')
            plt.close()
            
        print(f"Training plots saved to {output_dir}")
    
    def get_training_status(self) -> Dict:
        """Get current training status"""
        
        status = {
            'is_running': False,
            'current_step': 0,
            'current_epoch': 0,
            'latest_loss': None,
            'checkpoints': [],
            'total_runtime': 0
        }
        
        # Check if training process is running
        try:
            import psutil
            for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
                if 'llamafactory' in proc.info['name'] or \
                   any('llamafactory' in arg for arg in proc.info['cmdline']):
                    status['is_running'] = True
                    break
        except:
            pass
            
        # Get latest metrics
        metrics = self.parse_training_logs()
        if metrics:
            if 'step' in metrics and metrics['step']:
                status['current_step'] = max(metrics['step'])
            if 'epoch' in metrics and metrics['epoch']:
                status['current_epoch'] = max(metrics['epoch'])
            if 'train_loss' in metrics and metrics['train_loss']:
                status['latest_loss'] = metrics['train_loss'][-1]
                
        # List checkpoints
        if self.checkpoint_dir.exists():
            checkpoints = list(self.checkpoint_dir.glob("*/"))
            status['checkpoints'] = [str(cp.name) for cp in checkpoints]
            
        return status
    
    def generate_report(self, output_file: str = "/data/logs/training_report.md"):
        """Generate comprehensive training report"""
        
        status = self.get_training_status()
        metrics = self.parse_training_logs()
        
        report = f"""# GLM-4.5 Air GRPO Training Report

Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}

## Training Status
- **Running**: {status['is_running']}
- **Current Step**: {status['current_step']}
- **Current Epoch**: {status['current_epoch']:.2f}
- **Latest Loss**: {status['latest_loss']:.4f if status['latest_loss'] else 'N/A'}

## Checkpoints
"""
        
        for checkpoint in status['checkpoints']:
            report += f"- {checkpoint}\n"
            
        if metrics:
            report += f"""
## Training Metrics Summary
- **Total Steps**: {len(metrics.get('train_loss', []))}
- **Best Loss**: {min(metrics['train_loss']) if 'train_loss' in metrics else 'N/A'}
- **Latest Learning Rate**: {metrics['learning_rate'][-1] if 'learning_rate' in metrics else 'N/A'}

## Metrics Data
"""
            for metric, values in metrics.items():
                if values:
                    report += f"- **{metric}**: {len(values)} data points, latest: {values[-1]:.6f}\n"
        
        report += f"""
## Files and Directories
- **Log Directory**: {self.log_dir}
- **Checkpoint Directory**: {self.checkpoint_dir}
- **Plots**: {self.log_dir}/plots/

## Commands
```bash
# View live training logs
tail -f {self.log_dir}/*.log

# Monitor GPU usage
watch nvidia-smi

# Access TensorBoard
# Open http://localhost:6006 in browser
```
"""
        
        with open(output_file, 'w') as f:
            f.write(report)
            
        print(f"Training report saved to {output_file}")
    
    def monitor_training(self, interval: int = 60):
        """Continuously monitor training progress"""
        
        print("Starting training monitor...")
        print(f"Update interval: {interval} seconds")
        
        try:
            while True:
                status = self.get_training_status()
                
                print(f"\n[{time.strftime('%H:%M:%S')}] Training Status:")
                print(f"  Running: {status['is_running']}")
                print(f"  Step: {status['current_step']}")
                print(f"  Epoch: {status['current_epoch']:.2f}")
                print(f"  Latest Loss: {status['latest_loss']:.4f if status['latest_loss'] else 'N/A'}")
                
                # Generate plots and report every 10 minutes
                if status['current_step'] > 0 and status['current_step'] % 10 == 0:
                    self.generate_progress_plots()
                    self.generate_report()
                
                time.sleep(interval)
                
        except KeyboardInterrupt:
            print("\nMonitoring stopped by user")
            self.generate_report()

def main():
    parser = argparse.ArgumentParser(description="GLM-4.5 Air Training Monitor")
    parser.add_argument("--action", choices=['status', 'plots', 'report', 'monitor'], 
                       default='status', help="Action to perform")
    parser.add_argument("--log-dir", default="/data/logs", help="Directory containing training logs")
    parser.add_argument("--checkpoint-dir", default="/data/checkpoints", help="Directory containing checkpoints")
    parser.add_argument("--interval", type=int, default=60, help="Monitoring interval in seconds")
    
    args = parser.parse_args()
    
    monitor = TrainingMonitor(args.log_dir, args.checkpoint_dir)
    
    if args.action == 'status':
        status = monitor.get_training_status()
        print(json.dumps(status, indent=2))
        
    elif args.action == 'plots':
        monitor.generate_progress_plots()
        
    elif args.action == 'report':
        monitor.generate_report()
        
    elif args.action == 'monitor':
        monitor.monitor_training(args.interval)

if __name__ == "__main__":
    main()