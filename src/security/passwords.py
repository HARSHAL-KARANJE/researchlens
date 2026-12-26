# Password hashing with Argon2id (pwdlib): a slow, salted, memory-hard hash. The database
# stores only the hash; checking a password re-hashes it with the stored salt and settings.

from pwdlib import PasswordHash
from pwdlib.hashers.argon2 import Argon2Hasher

_hasher = PasswordHash((Argon2Hasher(),))

# A real hash of a random string: verifying against it when the email is unknown makes a
# failed login take the same time whether or not the account exists
_DUMMY = _hasher.hash("researchlens-timing-equaliser")


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password: str, password_hash: str | None) -> bool:
    if not password_hash:
        _hasher.verify(password, _DUMMY)
        return False
    try:
        return _hasher.verify(password, password_hash)
    except Exception:
        return False
