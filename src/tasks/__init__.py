from importlib.metadata import version

from packaging.version import Version
from mjlab.utils.lab_api.tasks.importer import import_packages

if Version(version("mjlab")) >= Version("1.6.0"):
  from .velocity.config import all_test6, dog27, tpout, yqz_000  # noqa: F401
  from . import jump  # noqa: F401
else:
  import_packages(__name__, ["utils", ".mdp", ".tpout", ".yqz_000", ".dog27", ".jump"])
