targetScope = 'subscription'

@description('The name of the resource group for the GLM-4.5 Air training infrastructure')
param resourceGroupName string

@description('The Azure region for deployment')
param location string = 'East US 2'

@description('Azure Machine Learning workspace name')
param amlWorkspaceName string

@description('Environment name (dev, staging, prod)')
param environmentName string = 'dev'

@description('Number of compute instances for distributed training')
param computeInstanceCount int = 5

@description('VM size for H100 GPU instances')
param vmSize string = 'Standard_NC80adis_H100_v5'

@description('SSH public key for VM access')
param sshPublicKey string

@description('Virtual network name for compute instances')
param vnetName string

@description('Subnet name for compute instances')
param subnetName string

@description('Resource group containing the virtual network')
param vnetResourceGroup string

// Create resource group (reference existing)
resource resourceGroup 'Microsoft.Resources/resourceGroups@2022-09-01' existing = {
  name: resourceGroupName
}

// Deploy Azure ML compute instances
module amlCompute 'modules/aml-compute.bicep' = {
  scope: resourceGroup
  name: 'aml-compute-deployment'
  params: {
    location: location
    environmentName: environmentName
    workspaceName: amlWorkspaceName
    instanceCount: computeInstanceCount
    vmSize: vmSize
    sshPublicKey: sshPublicKey
    vnetName: vnetName
    subnetName: subnetName
    vnetResourceGroup: vnetResourceGroup
  }
}

// Outputs
output resourceGroupName string = resourceGroup.name
output amlWorkspaceName string = amlWorkspaceName
output computeInstanceNames array = amlCompute.outputs.computeInstanceNames
output computeInstanceIds array = amlCompute.outputs.computeInstanceIds
