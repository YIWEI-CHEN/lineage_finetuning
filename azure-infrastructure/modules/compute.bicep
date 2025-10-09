@description('Azure region for deployment')
param location string

@description('Environment name')
param environmentName string

@description('Number of compute instances')
param instanceCount int = 5

@description('VM size for H100 instances')
param vmSize string = 'Standard_ND96amsr_A100_v4'

@description('Admin username')
param adminUsername string

@description('SSH public key')
param sshPublicKey string

@description('Subnet ID for compute instances')
param subnetId string

// Availability set for compute instances
resource availabilitySet 'Microsoft.Compute/availabilitySets@2023-03-01' = {
  name: 'avset-glm45-${environmentName}'
  location: location
  sku: {
    name: 'Aligned'
  }
  properties: {
    platformFaultDomainCount: 2
    platformUpdateDomainCount: 5
  }
}

// Network interfaces for compute instances
resource networkInterfaces 'Microsoft.Network/networkInterfaces@2023-04-01' = [for i in range(0, instanceCount): {
  name: 'nic-glm45-${environmentName}-${i}'
  location: location
  properties: {
    ipConfigurations: [
      {
        name: 'internal'
        properties: {
          privateIPAllocationMethod: 'Dynamic'
          subnet: {
            id: subnetId
          }
        }
      }
    ]
    enableAcceleratedNetworking: true  // Required for high-performance computing
    enableIPForwarding: false
  }
}]

// Virtual machines for distributed training
resource virtualMachines 'Microsoft.Compute/virtualMachines@2023-03-01' = [for i in range(0, instanceCount): {
  name: 'vm-glm45-${environmentName}-${i}'
  location: location
  properties: {
    availabilitySet: {
      id: availabilitySet.id
    }
    hardwareProfile: {
      vmSize: vmSize
    }
    osProfile: {
      computerName: 'glm45-node-${i}'
      adminUsername: adminUsername
      linuxConfiguration: {
        disablePasswordAuthentication: true
        ssh: {
          publicKeys: [
            {
              path: '/home/${adminUsername}/.ssh/authorized_keys'
              keyData: sshPublicKey
            }
          ]
        }
      }
    }
    storageProfile: {
      imageReference: {
        publisher: 'canonical'
        offer: '0001-com-ubuntu-server-focal'
        sku: '20_04-lts-gen2'
        version: 'latest'
      }
      osDisk: {
        createOption: 'FromImage'
        diskSizeGB: 128
        managedDisk: {
          storageAccountType: 'Premium_LRS'
        }
      }
      dataDisks: [
        {
          diskSizeGB: 2048
          lun: 0
          createOption: 'Empty'
          managedDisk: {
            storageAccountType: 'Premium_LRS'
          }
        }
      ]
    }
    networkProfile: {
      networkInterfaces: [
        {
          id: networkInterfaces[i].id
        }
      ]
    }
    priority: 'Regular'  // Use 'Spot' for cost savings with risk of interruption
  }
}]

// VM extensions for setup and configuration
resource vmExtensions 'Microsoft.Compute/virtualMachines/extensions@2023-03-01' = [for i in range(0, instanceCount): {
  name: '${virtualMachines[i].name}/setup-training-env'
  properties: {
    publisher: 'Microsoft.Azure.Extensions'
    type: 'CustomScript'
    typeHandlerVersion: '2.1'
    autoUpgradeMinorVersion: true
    settings: {
      fileUris: [
        'https://raw.githubusercontent.com/Azure/azure-quickstart-templates/master/application-workloads/nvidia/nvidia-gpu-ubuntu/install-nvidia.sh'
      ]
    }
    protectedSettings: {
      commandToExecute: '''
        #!/bin/bash
        set -e
        
        # Update system
        apt-get update
        apt-get upgrade -y
        
        # Install NVIDIA drivers and CUDA
        wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/cuda-keyring_1.0-1_all.deb
        dpkg -i cuda-keyring_1.0-1_all.deb
        apt-get update
        apt-get install -y cuda-12-2 nvidia-driver-535
        
        # Install Docker
        curl -fsSL https://get.docker.com -o get-docker.sh
        sh get-docker.sh
        usermod -aG docker ${adminUsername}
        
        # Install Docker Compose
        curl -L "https://github.com/docker/compose/releases/download/v2.20.0/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose
        chmod +x /usr/local/bin/docker-compose
        
        # Install NVIDIA Container Toolkit
        distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
        curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
        curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
          sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
          tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
        apt-get update
        apt-get install -y nvidia-container-toolkit
        nvidia-ctk runtime configure --runtime=docker
        systemctl restart docker
        
        # Install Python and pip
        apt-get install -y python3 python3-pip python3-venv
        
        # Mount data disk
        mkfs.ext4 /dev/sdc
        mkdir -p /data
        mount /dev/sdc /data
        echo '/dev/sdc /data ext4 defaults 0 0' >> /etc/fstab
        chown -R ${adminUsername}:${adminUsername} /data
        
        # Install Azure CLI
        curl -sL https://aka.ms/InstallAzureCLIDeb | bash
        
        # Create training directory
        mkdir -p /data/training
        mkdir -p /data/checkpoints
        mkdir -p /data/datasets
        chown -R ${adminUsername}:${adminUsername} /data
        
        # Reboot to ensure all drivers are loaded
        reboot
      '''
    }
  }
}]

// Outputs
output privateIPs array = [for i in range(0, instanceCount): networkInterfaces[i].properties.ipConfigurations[0].properties.privateIPAddress]
output vmNames array = [for i in range(0, instanceCount): virtualMachines[i].name]
output loadBalancerPublicIP string = 'configured-in-networking-module'