@description('Azure region for deployment')
param location string

@description('Environment name')
param environmentName string

// Storage account for models, datasets, and checkpoints
resource storageAccount 'Microsoft.Storage/storageAccounts@2023-01-01' = {
  name: 'stglm45${environmentName}${uniqueString(resourceGroup().id)}'
  location: location
  sku: {
    name: 'Premium_LRS'  // Premium SSD for high IOPS
  }
  kind: 'StorageV2'
  properties: {
    accessTier: 'Hot'
    allowBlobPublicAccess: false
    allowSharedKeyAccess: true
    encryption: {
      services: {
        blob: {
          enabled: true
        }
        file: {
          enabled: true
        }
      }
      keySource: 'Microsoft.Storage'
    }
    networkAcls: {
      defaultAction: 'Allow'  // Restrict to VNet in production
      bypass: 'AzureServices'
    }
    supportsHttpsTrafficOnly: true
  }
}

// File share for shared data across compute instances
resource fileShare 'Microsoft.Storage/storageAccounts/fileServices/shares@2023-01-01' = {
  name: '${storageAccount.name}/default/shared-data'
  properties: {
    shareQuota: 1024  // 1TB quota
    enabledProtocols: 'SMB'
    accessTier: 'Premium'
  }
}

// Container for model checkpoints
resource checkpointsContainer 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-01-01' = {
  name: '${storageAccount.name}/default/checkpoints'
  properties: {
    publicAccess: 'None'
  }
}

// Container for datasets
resource datasetsContainer 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-01-01' = {
  name: '${storageAccount.name}/default/datasets'
  properties: {
    publicAccess: 'None'
  }
}

// Container for training logs
resource logsContainer 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-01-01' = {
  name: '${storageAccount.name}/default/logs'
  properties: {
    publicAccess: 'None'
  }
}

// Managed disk for each compute instance (additional storage)
resource managedDisks 'Microsoft.Compute/disks@2023-04-02' = [for i in range(0, 5): {
  name: 'disk-data-glm45-${environmentName}-${i}'
  location: location
  sku: {
    name: 'Premium_LRS'
  }
  properties: {
    diskSizeGB: 2048  // 2TB per instance
    creationData: {
      createOption: 'Empty'
    }
    diskIOPSReadWrite: 7500  // High IOPS for training data
    diskMBpsReadWrite: 250   // High throughput
  }
}]

// Outputs
output storageAccountName string = storageAccount.name
output storageAccountId string = storageAccount.id
output fileShareName string = fileShare.name
output checkpointsContainerName string = 'checkpoints'
output datasetsContainerName string = 'datasets'
output logsContainerName string = 'logs'
output managedDiskIds array = [for i in range(0, 5): managedDisks[i].id]