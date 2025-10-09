targetScope = 'subscription'

@description('The name of the resource group for the GLM-4.5 Air training infrastructure')
param resourceGroupName string = 'rg-glm45-training'

@description('The Azure region for deployment')
param location string = 'East US'

@description('Environment name (dev, staging, prod)')
param environmentName string = 'dev'

@description('Number of compute instances for distributed training')
param computeInstanceCount int = 5

@description('VM size for H100 GPU instances')
param vmSize string = 'Standard_ND96amsr_A100_v4'

@description('Admin username for VMs')
param adminUsername string = 'azureuser'

@description('SSH public key for VM access')
param sshPublicKey string

// Create resource group
resource resourceGroup 'Microsoft.Resources/resourceGroups@2022-09-01' = {
  name: resourceGroupName
  location: location
  tags: {
    Environment: environmentName
    Project: 'GLM-4.5-Air-Training'
    Purpose: 'GRPO-Fine-tuning'
  }
}

// Deploy networking module
module networking 'modules/networking.bicep' = {
  scope: resourceGroup
  name: 'networking-deployment'
  params: {
    location: location
    environmentName: environmentName
  }
}

// Deploy storage module
module storage 'modules/storage.bicep' = {
  scope: resourceGroup
  name: 'storage-deployment'
  params: {
    location: location
    environmentName: environmentName
  }
}

// Deploy compute instances
module compute 'modules/compute.bicep' = {
  scope: resourceGroup
  name: 'compute-deployment'
  params: {
    location: location
    environmentName: environmentName
    instanceCount: computeInstanceCount
    vmSize: vmSize
    adminUsername: adminUsername
    sshPublicKey: sshPublicKey
    subnetId: networking.outputs.computeSubnetId
  }
}

// Outputs
output resourceGroupName string = resourceGroup.name
output vnetId string = networking.outputs.vnetId
output storageAccountName string = storage.outputs.storageAccountName
output computeInstanceIPs array = compute.outputs.privateIPs
output loadBalancerIP string = compute.outputs.loadBalancerPublicIP