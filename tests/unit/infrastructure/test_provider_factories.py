from app.infrastructure.auth.local_auth import LocalAuthProvider
from app.infrastructure.storage.local_storage import LocalStorageProvider
from app.infrastructure.secrets.env_secrets import EnvSecretsProvider


def test_local_auth_provider_constructs():
    provider = LocalAuthProvider()
    assert provider is not None


def test_local_storage_provider_constructs():
    provider = LocalStorageProvider(root_dir="./data/test-storage")
    assert provider is not None


def test_env_secrets_provider_constructs():
    provider = EnvSecretsProvider()
    assert provider is not None