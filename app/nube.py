"""Acceso a Azure Blob Storage sin llaves: identidad administrada en la nube, az login en local.

Una referencia al almacenamiento es la URL del blob, por ejemplo:
    https://stmlopsonnxsc.blob.core.windows.net/mlops/modelos/mnist/1.0.0/model.onnx
"""

from __future__ import annotations

from functools import lru_cache


def es_blob_azure(uri: str) -> bool:
    return uri.startswith("https://") and ".blob.core.windows.net/" in uri


@lru_cache(maxsize=1)
def credencial():
    """Credencial de Microsoft Entra ID.

    * En Container Apps: identidad administrada (variable AZURE_CLIENT_ID).
    * En GitHub Actions y en local: la sesión de Azure CLI (azure/login u «az login»).
    """
    from azure.identity import DefaultAzureCredential

    return DefaultAzureCredential(exclude_interactive_browser_credential=True)


def cliente_blob(uri: str):
    from azure.storage.blob import BlobClient

    return BlobClient.from_blob_url(uri, credential=credencial())
