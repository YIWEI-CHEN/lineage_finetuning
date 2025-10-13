@description('Azure region for deployment')
param location string

@description('Environment name')
param environmentName string

@description('Azure ML workspace name')
param workspaceName string

@description('Number of compute instances')
param instanceCount int = 5

@description('VM size for H100 instances')
param vmSize string = 'Standard_NC80adis_H100_v5'

@description('SSH public key')
param sshPublicKey string

@description('Virtual network name')
param vnetName string

@description('Subnet name')
param subnetName string

@description('Virtual network resource group')
param vnetResourceGroup string

// Reference existing Azure ML workspace in same resource group
resource amlWorkspace 'Microsoft.MachineLearningServices/workspaces@2025-09-01' existing = {
  name: workspaceName
}

// Reference existing virtual network and subnet
resource vnet 'Microsoft.Network/virtualNetworks@2024-05-01' existing = {
  name: vnetName
  scope: resourceGroup(vnetResourceGroup)
}

resource subnet 'Microsoft.Network/virtualNetworks/subnets@2024-05-01' existing = {
  name: subnetName
  parent: vnet
}

// Create Azure ML compute instances for distributed training
resource computeInstances 'Microsoft.MachineLearningServices/workspaces/computes@2025-09-01' = [for i in range(0, instanceCount): {
  name: 'glm45-h100-${environmentName}-${i}'
  parent: amlWorkspace
  location: location
  properties: {
    computeType: 'ComputeInstance'
    properties: {
      vmSize: vmSize
      applicationSharingPolicy: 'Shared'
      sshSettings: {
        sshPublicAccess: 'Enabled'
        adminPublicKey: sshPublicKey
      }
      subnet: {
        id: subnet.id
      }
      enableNodePublicIp: true
      schedules: {
        computeStartStop: []
      }
      setupScripts: {
        scripts: {
          creationScript: {
            scriptSource: 'inline'
            scriptData: base64('''
#!/bin/bash
set -e

echo "=== GLM-4.5 Air H100 Compute Instance Setup ==="

# Update system
sudo apt-get update
sudo apt-get upgrade -y

# Install NVIDIA drivers and CUDA (if not already installed)
if ! command -v nvidia-smi &> /dev/null; then
    echo "Installing NVIDIA drivers..."
    wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/cuda-keyring_1.0-1_all.deb
    sudo dpkg -i cuda-keyring_1.0-1_all.deb
    sudo apt-get update
    sudo apt-get install -y cuda-12-2 nvidia-driver-535
fi

# Install Docker
if ! command -v docker &> /dev/null; then
    echo "Installing Docker..."
    curl -fsSL https://get.docker.com -o get-docker.sh
    sudo sh get-docker.sh
    sudo usermod -aG docker $USER
fi

# Install NVIDIA Container Toolkit
if ! command -v nvidia-ctk &> /dev/null; then
    echo "Installing NVIDIA Container Toolkit..."
    distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
      sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
      sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
    sudo apt-get update
    sudo apt-get install -y nvidia-container-toolkit
    sudo nvidia-ctk runtime configure --runtime=docker
    sudo systemctl restart docker
fi

# Install Python and dependencies
sudo apt-get install -y python3.10 python3.10-venv python3.10-dev python3-pip
sudo apt-get install -y build-essential cmake git wget curl vim htop screen tmux

# Create training directories
sudo mkdir -p /data/{training,datasets,checkpoints,logs,models,results}
sudo chown -R azureuser:azureuser /data

# Install Azure CLI
if ! command -v az &> /dev/null; then
    curl -sL https://aka.ms/InstallAzureCLIDeb | sudo bash
fi

echo "Compute instance setup completed!"
echo "Ready for GLM-4.5 Air training"
''')
          }
        }
      }
    }
  }
}]

// Outputs
output computeInstanceNames array = [for i in range(0, instanceCount): computeInstances[i].name]
output computeInstanceIds array = [for i in range(0, instanceCount): computeInstances[i].id]
