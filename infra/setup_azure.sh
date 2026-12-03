#!/usr/bin/env bash
# =============================================================================
# Infraestructura en Azure para el despliegue automático (se corre UNA vez).
#
#   az login && gh auth login        # Azure CLI y GitHub CLI con sesión iniciada
#   bash infra/setup_azure.sh        # el repositorio de GitHub debe existir ya
#
# Crea, si no existen, dentro del grupo de recursos rg-mlops-onnx:
#   * Cuenta de almacenamiento + contenedor «mlops» (el «bucket»): registro de modelos,
#     datos de prueba, TXT de predicciones y registro de despliegues. Privado y sin
#     llaves de acceso: solo se entra con identidades de Microsoft Entra ID.
#   * Azure Container Registry para las imágenes de Docker.
#   * Entorno de Azure Container Apps (los servicios mnist-dev y mnist-prod los crea
#     el pipeline en su primer despliegue).
#   * Dos identidades administradas con mínimo privilegio:
#       - id-mnist-runtime   → la usan los contenedores (descargar imagen, escribir TXT).
#       - id-github-deployer → la usa GitHub Actions (publicar imágenes y desplegar).
#   * Credenciales federadas OIDC: GitHub Actions se autentica sin secretos y solo
#     desde las ramas dev/prod, los PR y los environments de este repositorio.
# =============================================================================
set -euo pipefail

UBICACION="${UBICACION:-eastus2}"
GRUPO="${GRUPO:-rg-mlops-onnx}"
CUENTA="${CUENTA:-stmlopsonnxsc}"
CONTENEDOR="mlops"
ACR="${ACR:-acrmlopsonnxsc}"
ENTORNO_APPS="${ENTORNO_APPS:-cae-mlops-onnx}"
GITHUB_REPO="${GITHUB_REPO:-emauro80sd/sanchez-y-cortes-despliegue-modelos-onnx}"
ID_RUNTIME="id-mnist-runtime"
ID_DEPLOYER="id-github-deployer"

SUSCRIPCION="$(az account show --query id -o tsv)"
TENANT="$(az account show --query tenantId -o tsv)"
echo "Suscripción: $(az account show --query name -o tsv) (${SUSCRIPCION})"

asignar_rol() { # asignar_rol <principalId> <rol> <ámbito>
  local intento
  for intento in 1 2 3 4 5 6; do
    if az role assignment create --assignee-object-id "$1" --assignee-principal-type ServicePrincipal \
         --role "$2" --scope "$3" -o none 2>/dev/null; then
      return 0
    fi
    sleep 10 # la identidad recién creada tarda unos segundos en propagarse
  done
  echo "No se pudo asignar el rol $2" >&2
  return 1
}

echo "==> 1/7 Proveedores de recursos y extensión de Container Apps"
for proveedor in Microsoft.App Microsoft.ContainerRegistry Microsoft.Storage Microsoft.ManagedIdentity; do
  az provider register --namespace "$proveedor" --wait
done
az extension add --name containerapp --upgrade --yes --only-show-errors

echo "==> 2/7 Grupo de recursos ${GRUPO} (${UBICACION})"
az group create --name "$GRUPO" --location "$UBICACION" -o none

echo "==> 3/7 Almacenamiento ${CUENTA}/${CONTENEDOR}"
az storage account create --name "$CUENTA" --resource-group "$GRUPO" --location "$UBICACION" \
  --sku Standard_LRS --kind StorageV2 --min-tls-version TLS1_2 \
  --allow-blob-public-access false --allow-shared-key-access false -o none
az storage container-rm create --storage-account "$CUENTA" --resource-group "$GRUPO" \
  --name "$CONTENEDOR" --public-access off -o none
ALMACENAMIENTO_ID="$(az storage account show --name "$CUENTA" --resource-group "$GRUPO" --query id -o tsv)"
# Quien corre este script también necesita permiso de datos para publicar modelos y datos de prueba
USUARIO_ID="$(az ad signed-in-user show --query id -o tsv 2>/dev/null || true)"
if [ -n "$USUARIO_ID" ]; then
  az role assignment create --assignee-object-id "$USUARIO_ID" --assignee-principal-type User \
    --role "Storage Blob Data Contributor" --scope "$ALMACENAMIENTO_ID" -o none
else
  echo "    Aviso: no se pudo leer su usuario en Entra ID; asígnese el rol 'Storage Blob Data Contributor' en el portal."
fi

echo "==> 4/7 Container Registry ${ACR}"
az acr create --name "$ACR" --resource-group "$GRUPO" --location "$UBICACION" --sku Basic \
  --admin-enabled false -o none
ACR_ID="$(az acr show --name "$ACR" --query id -o tsv)"

echo "==> 5/7 Entorno de Container Apps ${ENTORNO_APPS}"
# Modo WorkloadProfiles (perfil Consumption): el modo Express, el predeterminado, no admite varias
# revisiones activas, y el pipeline las usa para probar la revisión candidata antes de darle tráfico.
if ! az containerapp env show --name "$ENTORNO_APPS" --resource-group "$GRUPO" >/dev/null 2>&1; then
  az containerapp env create --name "$ENTORNO_APPS" --resource-group "$GRUPO" --location "$UBICACION" \
    --environment-mode WorkloadProfiles --logs-destination none -o none
fi

echo "==> 6/7 Identidades administradas y permisos (mínimo privilegio)"
az identity create --name "$ID_RUNTIME" --resource-group "$GRUPO" --location "$UBICACION" -o none
az identity create --name "$ID_DEPLOYER" --resource-group "$GRUPO" --location "$UBICACION" -o none
RUNTIME_PRINCIPAL="$(az identity show -n "$ID_RUNTIME" -g "$GRUPO" --query principalId -o tsv)"
RUNTIME_CLIENTE="$(az identity show -n "$ID_RUNTIME" -g "$GRUPO" --query clientId -o tsv)"
RUNTIME_ID="$(az identity show -n "$ID_RUNTIME" -g "$GRUPO" --query id -o tsv)"
DEPLOYER_PRINCIPAL="$(az identity show -n "$ID_DEPLOYER" -g "$GRUPO" --query principalId -o tsv)"
DEPLOYER_CLIENTE="$(az identity show -n "$ID_DEPLOYER" -g "$GRUPO" --query clientId -o tsv)"
GRUPO_ID="$(az group show --name "$GRUPO" --query id -o tsv)"

# Contenedores: descargar su imagen y escribir los TXT de predicciones
asignar_rol "$RUNTIME_PRINCIPAL" "AcrPull" "$ACR_ID"
asignar_rol "$RUNTIME_PRINCIPAL" "Storage Blob Data Contributor" "$ALMACENAMIENTO_ID"
# Pipeline: desplegar en el grupo, publicar imágenes y leer/escribir el almacenamiento
asignar_rol "$DEPLOYER_PRINCIPAL" "Contributor" "$GRUPO_ID"
asignar_rol "$DEPLOYER_PRINCIPAL" "AcrPush" "$ACR_ID"
asignar_rol "$DEPLOYER_PRINCIPAL" "Storage Blob Data Contributor" "$ALMACENAMIENTO_ID"

echo "==> 7/7 Credenciales federadas OIDC (GitHub Actions → Azure sin secretos)"
# GitHub firma el token con identificadores inmutables del dueño y del repositorio:
#   repo:<dueño>@<id del dueño>/<repo>@<id del repo>:<contexto>
# (el repositorio ya debe existir en GitHub; los ids se leen con la CLI gh)
read -r ID_DUENO ID_REPO < <(gh api "repos/${GITHUB_REPO}" --jq '"\(.owner.id) \(.id)"')
PREFIJO_SUJETO="repo:${GITHUB_REPO%%/*}@${ID_DUENO}/${GITHUB_REPO#*/}@${ID_REPO}"
for par in "rama-dev:ref:refs/heads/dev" "rama-prod:ref:refs/heads/prod" "pull-request:pull_request" \
           "entorno-dev:environment:dev" "entorno-prod:environment:prod"; do
  nombre="${par%%:*}"
  sujeto="${PREFIJO_SUJETO}:${par#*:}"
  accion=create
  if az identity federated-credential show --name "$nombre" --identity-name "$ID_DEPLOYER" \
       --resource-group "$GRUPO" >/dev/null 2>&1; then
    accion=update
  fi
  az identity federated-credential "$accion" --name "$nombre" --identity-name "$ID_DEPLOYER" \
    --resource-group "$GRUPO" --issuer "https://token.actions.githubusercontent.com" \
    --subject "$sujeto" --audiences "api://AzureADTokenExchange" -o none
  echo "    ${sujeto}"
done

cat <<EOF

Listo. Variables del repositorio para el workflow (no son secretos):

gh variable set AZURE_CLIENT_ID         --repo ${GITHUB_REPO} --body "${DEPLOYER_CLIENTE}"
gh variable set AZURE_TENANT_ID         --repo ${GITHUB_REPO} --body "${TENANT}"
gh variable set AZURE_SUBSCRIPTION_ID   --repo ${GITHUB_REPO} --body "${SUSCRIPCION}"
gh variable set AZURE_RESOURCE_GROUP    --repo ${GITHUB_REPO} --body "${GRUPO}"
gh variable set ACR_NAME                --repo ${GITHUB_REPO} --body "${ACR}"
gh variable set ACA_ENVIRONMENT         --repo ${GITHUB_REPO} --body "${ENTORNO_APPS}"
gh variable set RUNTIME_IDENTITY_ID     --repo ${GITHUB_REPO} --body "${RUNTIME_ID}"
gh variable set RUNTIME_CLIENT_ID       --repo ${GITHUB_REPO} --body "${RUNTIME_CLIENTE}"
gh variable set ALMACENAMIENTO_URL      --repo ${GITHUB_REPO} --body "https://${CUENTA}.blob.core.windows.net/${CONTENEDOR}"
EOF
