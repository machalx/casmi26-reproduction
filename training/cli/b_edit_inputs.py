"""CASMI b edit inputs."""

from src.common.content_hash import file_sha256


def checked(path, expected):
    if file_sha256(path) != expected:
        raise ValueError(f"input digest mismatch: {path}")
    return path
