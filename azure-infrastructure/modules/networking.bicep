@description('Azure region for deployment')
param location string

@description('Environment name')
param environmentName string

// Virtual Network
resource vnet 'Microsoft.Network/virtualNetworks@2023-04-01' = {
  name: 'vnet-glm45-${environmentName}'
  location: location
  properties: {
    addressSpace: {
      addressPrefixes: [
        '10.0.0.0/16'
      ]
    }
    subnets: [
      {
        name: 'subnet-compute'
        properties: {
          addressPrefix: '10.0.1.0/24'
          networkSecurityGroup: {
            id: nsgCompute.id
          }
        }
      }
      {
        name: 'subnet-storage'
        properties: {
          addressPrefix: '10.0.2.0/24'
          serviceEndpoints: [
            {
              service: 'Microsoft.Storage'
            }
          ]
        }
      }
    ]
  }
}

// Network Security Group for compute instances
resource nsgCompute 'Microsoft.Network/networkSecurityGroups@2023-04-01' = {
  name: 'nsg-compute-glm45-${environmentName}'
  location: location
  properties: {
    securityRules: [
      {
        name: 'AllowSSH'
        properties: {
          priority: 1000
          protocol: 'Tcp'
          access: 'Allow'
          direction: 'Inbound'
          sourceAddressPrefix: '*'
          sourcePortRange: '*'
          destinationAddressPrefix: '*'
          destinationPortRange: '22'
        }
      }
      {
        name: 'AllowDistributedTraining'
        properties: {
          priority: 1100
          protocol: 'Tcp'
          access: 'Allow'
          direction: 'Inbound'
          sourceAddressPrefix: '10.0.1.0/24'
          sourcePortRange: '*'
          destinationAddressPrefix: '10.0.1.0/24'
          destinationPortRanges: [
            '29500-29510'  // PyTorch distributed training ports
            '6379'         // Redis for coordination
            '8080-8090'    // TensorBoard and monitoring
          ]
        }
      }
      {
        name: 'AllowNVLink'
        properties: {
          priority: 1200
          protocol: '*'
          access: 'Allow'
          direction: 'Inbound'
          sourceAddressPrefix: '10.0.1.0/24'
          sourcePortRange: '*'
          destinationAddressPrefix: '10.0.1.0/24'
          destinationPortRange: '*'
        }
      }
    ]
  }
}

// Public IP for load balancer
resource publicIPLB 'Microsoft.Network/publicIPAddresses@2023-04-01' = {
  name: 'pip-lb-glm45-${environmentName}'
  location: location
  sku: {
    name: 'Standard'
  }
  properties: {
    publicIPAllocationMethod: 'Static'
    dnsSettings: {
      domainNameLabel: 'glm45-training-${environmentName}-${uniqueString(resourceGroup().id)}'
    }
  }
}

// Load balancer for accessing compute instances
resource loadBalancer 'Microsoft.Network/loadBalancers@2023-04-01' = {
  name: 'lb-glm45-${environmentName}'
  location: location
  sku: {
    name: 'Standard'
  }
  properties: {
    frontendIPConfigurations: [
      {
        name: 'frontend'
        properties: {
          publicIPAddress: {
            id: publicIPLB.id
          }
        }
      }
    ]
    backendAddressPools: [
      {
        name: 'backend-pool'
      }
    ]
    loadBalancingRules: [
      {
        name: 'ssh-rule'
        properties: {
          frontendIPConfiguration: {
            id: resourceId('Microsoft.Network/loadBalancers/frontendIPConfigurations', 'lb-glm45-${environmentName}', 'frontend')
          }
          backendAddressPool: {
            id: resourceId('Microsoft.Network/loadBalancers/backendAddressPools', 'lb-glm45-${environmentName}', 'backend-pool')
          }
          protocol: 'Tcp'
          frontendPort: 22
          backendPort: 22
          enableFloatingIP: false
          idleTimeoutInMinutes: 15
          probe: {
            id: resourceId('Microsoft.Network/loadBalancers/probes', 'lb-glm45-${environmentName}', 'ssh-probe')
          }
        }
      }
    ]
    probes: [
      {
        name: 'ssh-probe'
        properties: {
          protocol: 'Tcp'
          port: 22
          intervalInSeconds: 15
          numberOfProbes: 2
        }
      }
    ]
  }
}

// Outputs
output vnetId string = vnet.id
output computeSubnetId string = vnet.properties.subnets[0].id
output storageSubnetId string = vnet.properties.subnets[1].id
output loadBalancerBackendPoolId string = loadBalancer.properties.backendAddressPools[0].id
output publicIPAddress string = publicIPLB.properties.ipAddress