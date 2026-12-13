from importlib.metadata import PackageNotFoundError, version


def embedding_cache_identity(model: str, revision: str, prefix: str) -> dict[str, str]:
    """Identify the pinned model and embedding preprocessing used by a title cache."""
    identity = {"model": model, "revision": revision, "prefix": prefix, "normalization": "l2"}
    for package in ("sentence-transformers", "transformers", "torch"):
        try:
            identity[package] = version(package)
        except PackageNotFoundError:
            identity[package] = "not-installed"
    return identity
