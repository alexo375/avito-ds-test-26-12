import platform
from importlib.metadata import PackageNotFoundError, version


def runtime_versions(packages: list[str]) -> dict[str, str]:
    """Return Python and installed distribution versions for named packages."""
    result = {"python": platform.python_version()}
    for package in packages:
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "not-installed"
    return result
