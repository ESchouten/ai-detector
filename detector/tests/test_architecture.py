import os
import shutil
import subprocess
import sys
from pathlib import Path

import grimp
import pytest

DIRECTORY = Path(__file__).resolve().parents[1]
PACKAGE = DIRECTORY / "src" / "aidetector"
CONTRACTS = DIRECTORY / ".importlinter"


@pytest.fixture(scope="module")
def import_graph():
    return grimp.build_graph(
        "aidetector",
        include_external_packages=True,
        exclude_type_checking_imports=False,
        cache_dir=None,
    )


def run_contracts(source_root, working_directory):
    # Import Linter configures logging. Its CLI must not change the test process.
    return subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "from importlinter.cli import lint_imports; "
            "import sys; "
            "raise SystemExit(lint_imports(sys.argv[1], no_cache=True, no_logo=True))",
            str(CONTRACTS),
        ],
        cwd=working_directory,
        env={**os.environ, "PYTHONPATH": str(source_root)},
        capture_output=True,
        text=True,
        timeout=20,
    )


def test_declared_architecture_contracts_hold(tmp_path):
    process = run_contracts(PACKAGE.parent, tmp_path)
    assert process.returncode == 0, process.stdout + process.stderr


def test_architecture_graph_covers_every_source_module(import_graph):
    source_modules = set()
    for path in PACKAGE.rglob("*.py"):
        parts = path.relative_to(PACKAGE).with_suffix("").parts
        if path.name == "__init__.py":
            parts = parts[:-1]
        source_modules.add(".".join(("aidetector", *parts)))
    discovered = {
        module
        for module in import_graph.modules
        if module == "aidetector" or module.startswith("aidetector.")
    }
    assert source_modules == discovered, (
        "Architecture graph must cover every source module. "
        f"Missing: {sorted(source_modules - discovered)}; "
        f"unexpected: {sorted(discovered - source_modules)}. "
        "Check that each package directory contains __init__.py."
    )


def test_domain_and_application_have_only_their_explicit_dependencies(import_graph):
    allowed = {
        "domain": {
            "__future__",
            "bisect",  # Where a tracked object was at a moment, among many.
            "dataclasses",
            "datetime",
            "enum",
            "typing",
            "collections",
            "aidetector.domain",
        },
        "application": {
            "__future__",
            "dataclasses",
            "datetime",
            "typing",
            "collections",
            "logging",
            "uuid",  # Delivery assigns an identity shared by independent exporters.
            "aidetector.domain",
            "aidetector.application",
        },
        # It decides by numbers alone: no pictures, models, files or threads.
        "individuals": {
            "__future__",
            "dataclasses",
            "datetime",
            "typing",
            "collections",
            "functools",
            "itertools",
            "operator",
            "math",
            "hashlib",
            "logging",
            "numpy",
            "aidetector.domain",
            "aidetector.contract",
            "aidetector.configuration",
            "aidetector.individuals",
        },
    }
    for layer, roots in allowed.items():
        for module in import_graph.modules:
            if module == f"aidetector.{layer}" or module.startswith(
                f"aidetector.{layer}."
            ):
                for dependency in import_graph.find_modules_directly_imported_by(
                    module
                ):
                    # Image annotations deliberately retain this one static
                    # representation dependency. The -S probe forbids loading it.
                    if module == "aidetector.domain.models" and dependency == "numpy":
                        continue
                    assert any(
                        dependency == root or dependency.startswith(root + ".")
                        for root in roots
                    ), f"{module} must not import {dependency}"


def test_internal_cycles_including_package_initializers(import_graph):
    # Import Linter checks sibling packages. Reverse chains also catch a package
    # initializer and its descendant importing each other.
    for module in import_graph.modules:
        if module == "aidetector" or module.startswith("aidetector."):
            for dependency in import_graph.find_modules_directly_imported_by(module):
                if dependency != module and dependency.startswith("aidetector"):
                    reverse = import_graph.find_shortest_chain(dependency, module)
                    assert reverse is None, (module, *reverse)


@pytest.mark.parametrize(
    "module, statement, contract",
    [
        (
            "application/pipeline.py",
            "from aidetector import configuration\n",
            "Use cases and runtime",
        ),
        (
            "adapters/http.py",
            "from aidetector import version\n",
            "Adapters receive build settings",
        ),
        (
            "domain/models.py",
            "from aidetector.domain import events\n",
            "Packages and their descendants",
        ),
        (
            "domain/models.py",
            "if TYPE_CHECKING:\n"
            "    from aidetector.adapters.exporters.disk import DiskExporter\n",
            "Dependencies point",
        ),
        (
            "adapters/inference/onnx.py",
            "def deferred():\n    import aidetector.adapters.sources.streams\n",
            "Source, inference, individuals and exporter adapters",
        ),
        (
            "adapters/individuals/register.py",
            "from aidetector.adapters.exporters import metadata\n",
            "Source, inference, individuals and exporter adapters",
        ),
    ],
)
def test_contracts_reject_real_boundary_violations(
    tmp_path, module, statement, contract
):
    copy = tmp_path / "aidetector"
    shutil.copytree(PACKAGE, copy, ignore=shutil.ignore_patterns("__pycache__"))
    with (copy / module).open("a") as output:
        output.write("\n" + statement)
    process = run_contracts(tmp_path, tmp_path)
    assert process.returncode == 1, process.stdout + process.stderr
    assert any(
        line.startswith(contract) and line.endswith("BROKEN")
        for line in process.stdout.splitlines()
    ), process.stdout
