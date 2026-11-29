@description('Azure region for deployment')
param location string = 'eastus'

@description('Resource group name')
param resourceGroupName string = 'dealdesk-rg'

@description('Container App environment name')
param environmentName string = 'dealdesk-env'

@description('Container App name for API')
param apiContainerAppName string = 'dealdesk-api'

@description('Container App name for UI')
param uiContainerAppName string = 'dealdesk-ui'

@description('ACR registry name')
param registryName string = 'dealdeskregistry'

resource rg 'Microsoft.Resources/resourceGroups@2022-09-01' = {
  name: resourceGroupName
  location: location
}

resource environment 'Microsoft.App/managedEnvironments@2023-04-01-preview' = {
  name: environmentName
  location: rg.location
}

resource acr 'Microsoft.ContainerRegistry/registries@2023-01-01-preview' = {
  name: registryName
  location: rg.location
  sku: {
    name: 'Basic'
  }
}

resource apiApp 'Microsoft.App/containerApps@2023-04-01-preview' = {
  name: apiContainerAppName
  location: rg.location
  properties: {
    environmentId: environment.id
    configuration: {
      ingress: {
        external: true
        targetPort: 8000
      }
    }
    template: {
      containers: [
        {
          name: 'api'
          image: '${acr.loginServer}/dealdesk-api:latest'
          resources: {
            cpu: 1.0
            memory: '2Gi'
          }
        }
      ]
    }
  }
}

resource uiApp 'Microsoft.App/containerApps@2023-04-01-preview' = {
  name: uiContainerAppName
  location: rg.location
  properties: {
    environmentId: environment.id
    configuration: {
      ingress: {
        external: true
        targetPort: 8501
      }
    }
    template: {
      containers: [
        {
          name: 'ui'
          image: '${acr.loginServer}/dealdesk-ui:latest'
          resources: {
            cpu: 0.5
            memory: '1Gi'
          }
        }
      ]
    }
  }
}