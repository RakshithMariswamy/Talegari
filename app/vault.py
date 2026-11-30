"""Encrypts third-party API keys at rest (Fernet / AES-128-CBC + HMAC).

Master key: env RAG_SECRET_KEY, else a generated file in the data dir.
Production: load the master key from a KMS / Vault, never from disk next to the data.
"""
import os

from cryptography.fernet import Fernet, InvalidToken

from .config import settings

_fernet: Fernet | None = None


def _get() -> Fernet:
    global _fernet
    if _fernet is None:
        key = os.environ.get("RAG_SECRET_KEY")
        if not key:
            path = settings.data_dir / "secret.key"
            if not path.exists():
                path.write_bytes(Fernet.generate_key())
                try:
                    os.chmod(path, 0o600)
                except OSError:
                    pass
            key = path.read_text().strip()
        _fernet = Fernet(key.encode())
    return _fernet


def encrypt(value: str) -> str:
    return _get().encrypt(value.encode()).decode()


def decrypt(token: str) -> str:
    try:
        return _get().decrypt(token.encode()).decode()
    except InvalidToken:
        raise ValueError("Stored key cannot be decrypted (master key changed?)") from None


def mask(value: str) -> str:
    return f"{value[:3]}…{value[-4:]}" if len(value) > 10 else "••••"
