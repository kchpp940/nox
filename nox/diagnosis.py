# Copyright 2016 Alethea Katherine Flowers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import enum
import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from nox.logger import logger

if TYPE_CHECKING:
    from argparse import Namespace
    from collections.abc import Iterable

    from nox.sessions import SessionRunner


__all__ = [
    "Diagnostic",
    "DiagnosisCheckType",
    "DiagnosisLevel",
    "DiagnosisResult",
    "run_project_diagnosis",
    "run_session_diagnosis",
]


def __dir__() -> list[str]:
    return __all__


class DiagnosisLevel(enum.Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class DiagnosisCheckType(enum.Enum):
    INTERPRETER = "interpreter"
    VIRTUALENV = "virtualenv"
    DEPENDENCY_LOCK = "dependency_lock"
    EXTERNAL_COMMAND = "external_command"
    ENVIRONMENT_VARIABLE = "environment_variable"
    CACHE_DIRECTORY = "cache_directory"
    CONFIGURATION = "configuration"


@dataclass
class DiagnosisResult:
    level: DiagnosisLevel
    check_type: DiagnosisCheckType
    message: str
    fix_suggestions: list[str] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)

    def serialize(self) -> dict[str, Any]:
        return {
            "level": self.level.value,
            "check_type": self.check_type.value,
            "message": self.message,
            "fix_suggestions": self.fix_suggestions,
            "context": self.context,
        }

    def log(self, logger: Any) -> None:
        if self.level == DiagnosisLevel.ERROR:
            logger.error(self.message)
        elif self.level == DiagnosisLevel.WARNING:
            logger.warning(self.message)
        else:
            logger.info(self.message)
        for suggestion in self.fix_suggestions:
            logger.info(f"  💡 Suggestion: {suggestion}")


class Diagnostic:
    def __init__(self, config: Namespace | None = None):
        self.config = config
        self.results: list[DiagnosisResult] = []

    def add_result(
        self,
        level: DiagnosisLevel,
        check_type: DiagnosisCheckType,
        message: str,
        fix_suggestions: list[str] | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        self.results.append(
            DiagnosisResult(
                level=level,
                check_type=check_type,
                message=message,
                fix_suggestions=fix_suggestions or [],
                context=context or {},
            )
        )

    def check_interpreter_version(
        self, expected_version: str | None = None, interpreter: str | None = None
    ) -> None:
        if interpreter is None:
            interpreter = sys.executable

        try:
            result = subprocess.run(
                [interpreter, "--version"],
                capture_output=True,
                text=True,
                check=False,
            )
            version_output = result.stdout.strip() or result.stderr.strip()
        except (FileNotFoundError, PermissionError):
            self.add_result(
                DiagnosisLevel.ERROR,
                DiagnosisCheckType.INTERPRETER,
                f"Python interpreter not found at: {interpreter}",
                fix_suggestions=[
                    "Verify Python is installed and in PATH",
                    "Check if the interpreter path is correct",
                ],
                context={"interpreter": interpreter},
            )
            return

        if expected_version:
            import re

            version_match = re.search(r"Python (\d+\.\d+\.\d+)", version_output)
            if version_match:
                actual_version = version_match.group(1)
                if not actual_version.startswith(expected_version.replace(".", "", 1)[0] if len(expected_version) == 1 else expected_version):
                    self.add_result(
                        DiagnosisLevel.WARNING,
                        DiagnosisCheckType.INTERPRETER,
                        f"Python version mismatch. Expected {expected_version}, got {actual_version}",
                        fix_suggestions=[
                            f"Install Python {expected_version}",
                            "Use --force-python to override the interpreter",
                        ],
                        context={
                            "expected": expected_version,
                            "actual": actual_version,
                        },
                    )

    def check_virtualenv(self, envdir: str, session_name: str | None = None) -> None:
        env_path = Path(envdir)

        if not env_path.exists():
            self.add_result(
                DiagnosisLevel.INFO,
                DiagnosisCheckType.VIRTUALENV,
                f"Virtual environment does not exist yet at: {envdir}",
                fix_suggestions=[
                    "This is expected for first-time runs",
                    "Nox will create the virtual environment automatically",
                ],
                context={"envdir": envdir, "session_name": session_name},
            )
            return

        if not env_path.is_dir():
            self.add_result(
                DiagnosisLevel.ERROR,
                DiagnosisCheckType.VIRTUALENV,
                f"Virtual environment path exists but is not a directory: {envdir}",
                fix_suggestions=[
                    f"Remove the file at {envdir}",
                    f"Use --recreate to force re-create the environment",
                ],
                context={"envdir": envdir},
            )
            return

        bin_dir = env_path / "Scripts" if sys.platform.startswith("win") else env_path / "bin"
        python_exe = "python.exe" if sys.platform.startswith("win") else "python"

        if not (bin_dir / python_exe).exists():
            self.add_result(
                DiagnosisLevel.WARNING,
                DiagnosisCheckType.VIRTUALENV,
                f"Virtual environment at {envdir} appears to be corrupted (missing python executable)",
                fix_suggestions=[
                    f"Delete {envdir} and let Nox recreate it",
                    "Use --recreate flag to force re-creation",
                ],
                context={"envdir": envdir, "missing_file": str(bin_dir / python_exe)},
            )

        pyvenv_cfg = env_path / "pyvenv.cfg"
        if not pyvenv_cfg.exists():
            self.add_result(
                DiagnosisLevel.WARNING,
                DiagnosisCheckType.VIRTUALENV,
                f"Virtual environment at {envdir} is missing pyvenv.cfg",
                fix_suggestions=[
                    "Consider recreating the virtual environment",
                ],
                context={"envdir": envdir},
            )

    def check_dependency_lock(self, project_dir: str) -> None:
        lock_files = [
            ("Pipfile.lock", "Pipenv"),
            ("poetry.lock", "Poetry"),
            ("requirements-lock.txt", "pip-tools"),
            ("requirements.txt", "pip (manual)"),
            ("setup.py", "setuptools"),
            ("pyproject.toml", "modern build system"),
        ]

        found_locks = []
        for lock_file, tool in lock_files:
            if Path(project_dir) / lock_file:
                if (Path(project_dir) / lock_file).exists():
                    found_locks.append((lock_file, tool))

        if not found_locks:
            self.add_result(
                DiagnosisLevel.INFO,
                DiagnosisCheckType.DEPENDENCY_LOCK,
                "No dependency lock file found in project directory",
                fix_suggestions=[
                    "Consider using a dependency lock file for reproducible builds",
                    "Options: Pipfile.lock, poetry.lock, or requirements-lock.txt",
                ],
                context={"project_dir": project_dir},
            )
        else:
            self.add_result(
                DiagnosisLevel.INFO,
                DiagnosisCheckType.DEPENDENCY_LOCK,
                f"Found dependency files: {', '.join(f[0] for f in found_locks)}",
                context={"project_dir": project_dir, "found_files": found_locks},
            )

        if len([f for f in found_locks if f[0] in ("Pipfile.lock", "poetry.lock")]) > 1:
            self.add_result(
                DiagnosisLevel.WARNING,
                DiagnosisCheckType.DEPENDENCY_LOCK,
                "Multiple package manager lock files found, this may cause confusion",
                fix_suggestions=[
                    "Choose one package manager (Pipenv or Poetry)",
                    "Remove unused lock files to avoid confusion",
                ],
                context={"found_locks": found_locks},
            )

    def check_external_command(self, command: str, required: bool = False) -> None:
        cmd_path = shutil.which(command)

        if cmd_path is None:
            level = DiagnosisLevel.ERROR if required else DiagnosisLevel.WARNING
            self.add_result(
                level,
                DiagnosisCheckType.EXTERNAL_COMMAND,
                f"External command '{command}' not found in PATH",
                fix_suggestions=[
                    f"Install {command} to use this feature",
                    f"Add {command} to your PATH",
                    f"Verify {command} is correctly installed",
                ],
                context={"command": command, "required": required},
            )
        else:
            self.add_result(
                DiagnosisLevel.INFO,
                DiagnosisCheckType.EXTERNAL_COMMAND,
                f"Found external command '{command}' at: {cmd_path}",
                context={"command": command, "path": cmd_path},
            )

    def check_environment_variable(
        self,
        var_name: str,
        expected_value: str | None = None,
        required: bool = False,
    ) -> None:
        actual_value = os.environ.get(var_name)

        if actual_value is None:
            if required:
                self.add_result(
                    DiagnosisLevel.ERROR,
                    DiagnosisCheckType.ENVIRONMENT_VARIABLE,
                    f"Required environment variable '{var_name}' is not set",
                    fix_suggestions=[
                        f"Set the {var_name} environment variable",
                        f"Example: export {var_name}=<value>",
                    ],
                    context={"variable": var_name, "required": required},
                )
            else:
                self.add_result(
                    DiagnosisLevel.INFO,
                    DiagnosisCheckType.ENVIRONMENT_VARIABLE,
                    f"Environment variable '{var_name}' is not set (optional)",
                    context={"variable": var_name, "required": required},
                )
        else:
            if expected_value is not None and actual_value != expected_value:
                self.add_result(
                    DiagnosisLevel.WARNING,
                    DiagnosisCheckType.ENVIRONMENT_VARIABLE,
                    f"Environment variable '{var_name}' has unexpected value",
                    fix_suggestions=[
                        f"Expected: {expected_value}",
                        f"Current: {actual_value}",
                        "Update the environment variable if needed",
                    ],
                    context={
                        "variable": var_name,
                        "expected": expected_value,
                        "actual": actual_value,
                    },
                )
            else:
                self.add_result(
                    DiagnosisLevel.INFO,
                    DiagnosisCheckType.ENVIRONMENT_VARIABLE,
                    f"Environment variable '{var_name}' is set",
                    context={"variable": var_name, "value_set": bool(actual_value)},
                )

    def check_cache_directory(self, cache_dir: str, min_free_space_mb: int = 100) -> None:
        cache_path = Path(cache_dir)

        if not cache_path.exists():
            self.add_result(
                DiagnosisLevel.INFO,
                DiagnosisCheckType.CACHE_DIRECTORY,
                f"Cache directory does not exist yet: {cache_dir}",
                fix_suggestions=[
                    "This is normal for first-time runs",
                    "Nox will create the cache directory as needed",
                ],
                context={"cache_dir": cache_dir},
            )
            return

        if not cache_path.is_dir():
            self.add_result(
                DiagnosisLevel.ERROR,
                DiagnosisCheckType.CACHE_DIRECTORY,
                f"Cache path exists but is not a directory: {cache_dir}",
                fix_suggestions=[
                    f"Remove the file at {cache_dir}",
                    "Verify the cache directory configuration",
                ],
                context={"cache_dir": cache_dir},
            )
            return

        try:
            import shutil

            total, used, free = shutil.disk_usage(cache_path)
            free_mb = free // (1024 * 1024)

            if free_mb < min_free_space_mb:
                self.add_result(
                    DiagnosisLevel.WARNING,
                    DiagnosisCheckType.CACHE_DIRECTORY,
                    f"Cache directory has low disk space: {free_mb} MB free (minimum recommended: {min_free_space_mb} MB)",
                    fix_suggestions=[
                        "Clean up unused files in the cache directory",
                        "Move the cache to a drive with more free space",
                        f"Use --envdir to specify a different location",
                    ],
                    context={
                        "cache_dir": cache_dir,
                        "free_mb": free_mb,
                        "min_required_mb": min_free_space_mb,
                    },
                )
            else:
                self.add_result(
                    DiagnosisLevel.INFO,
                    DiagnosisCheckType.CACHE_DIRECTORY,
                    f"Cache directory has sufficient space: {free_mb} MB free",
                    context={"cache_dir": cache_dir, "free_mb": free_mb},
                )
        except OSError as e:
            self.add_result(
                DiagnosisLevel.WARNING,
                DiagnosisCheckType.CACHE_DIRECTORY,
                f"Could not check cache directory space: {e}",
                context={"cache_dir": cache_dir, "error": str(e)},
            )

    def check_noxfile_configuration(self, noxfile_path: str) -> None:
        noxfile = Path(noxfile_path)

        if not noxfile.exists():
            self.add_result(
                DiagnosisLevel.ERROR,
                DiagnosisCheckType.CONFIGURATION,
                f"Noxfile not found at: {noxfile_path}",
                fix_suggestions=[
                    "Create a noxfile.py in your project directory",
                    "Use -f/--noxfile to specify a different location",
                ],
                context={"noxfile_path": noxfile_path},
            )
            return

        if noxfile.is_dir():
            self.add_result(
                DiagnosisLevel.ERROR,
                DiagnosisCheckType.CONFIGURATION,
                f"Noxfile path is a directory, not a file: {noxfile_path}",
                fix_suggestions=[
                    "Specify the path to the noxfile.py file",
                ],
                context={"noxfile_path": noxfile_path},
            )
            return

        try:
            with open(noxfile, "r", encoding="utf-8") as f:
                content = f.read()

            import ast

            ast.parse(content, filename=str(noxfile))

            self.add_result(
                DiagnosisLevel.INFO,
                DiagnosisCheckType.CONFIGURATION,
                f"Noxfile syntax is valid: {noxfile_path}",
                context={"noxfile_path": noxfile_path},
            )

            if "import nox" not in content and "from nox" not in content:
                self.add_result(
                    DiagnosisLevel.WARNING,
                    DiagnosisCheckType.CONFIGURATION,
                    "Noxfile does not import nox module",
                    fix_suggestions=[
                        "Add 'import nox' at the top of your noxfile",
                        "Or use 'from nox import session'",
                    ],
                    context={"noxfile_path": noxfile_path},
                )

        except SyntaxError as e:
            self.add_result(
                DiagnosisLevel.ERROR,
                DiagnosisCheckType.CONFIGURATION,
                f"Noxfile has syntax error: {e}",
                fix_suggestions=[
                    "Fix the syntax error in your noxfile",
                    f"Check line {e.lineno} near {e.text}",
                ],
                context={
                    "noxfile_path": noxfile_path,
                    "error": str(e),
                    "line": e.lineno,
                },
            )
        except OSError as e:
            self.add_result(
                DiagnosisLevel.ERROR,
                DiagnosisCheckType.CONFIGURATION,
                f"Could not read noxfile: {e}",
                fix_suggestions=[
                    "Check file permissions",
                    "Verify the file exists",
                ],
                context={"noxfile_path": noxfile_path, "error": str(e)},
            )

    def get_results(
        self, level: DiagnosisLevel | None = None, check_type: DiagnosisCheckType | None = None
    ) -> list[DiagnosisResult]:
        results = self.results
        if level is not None:
            results = [r for r in results if r.level == level]
        if check_type is not None:
            results = [r for r in results if r.check_type == check_type]
        return results

    def has_errors(self) -> bool:
        return any(r.level == DiagnosisLevel.ERROR for r in self.results)

    def has_warnings(self) -> bool:
        return any(r.level == DiagnosisLevel.WARNING for r in self.results)

    def serialize(self) -> dict[str, Any]:
        return {
            "results": [r.serialize() for r in self.results],
            "summary": {
                "total": len(self.results),
                "errors": sum(1 for r in self.results if r.level == DiagnosisLevel.ERROR),
                "warnings": sum(1 for r in self.results if r.level == DiagnosisLevel.WARNING),
                "infos": sum(1 for r in self.results if r.level == DiagnosisLevel.INFO),
            },
        }


def run_project_diagnosis(config: Namespace) -> Diagnostic:
    diagnostic = Diagnostic(config)

    enabled_checks = getattr(config, "diagnosis_checks", None)
    if enabled_checks is None:
        enabled_checks = [
            DiagnosisCheckType.CONFIGURATION,
            DiagnosisCheckType.DEPENDENCY_LOCK,
            DiagnosisCheckType.CACHE_DIRECTORY,
            DiagnosisCheckType.INTERPRETER,
        ]
    else:
        enabled_checks = [DiagnosisCheckType(c) for c in enabled_checks]

    if not getattr(config, "diagnosis", False):
        return diagnostic

    logger.info("Running project-level environment diagnosis...")

    project_dir = os.path.dirname(os.path.abspath(config.noxfile)) if hasattr(config, "noxfile") else os.getcwd()

    if DiagnosisCheckType.CONFIGURATION in enabled_checks:
        if hasattr(config, "noxfile"):
            diagnostic.check_noxfile_configuration(config.noxfile)

    if DiagnosisCheckType.DEPENDENCY_LOCK in enabled_checks:
        diagnostic.check_dependency_lock(project_dir)

    if DiagnosisCheckType.INTERPRETER in enabled_checks:
        diagnostic.check_interpreter_version()

    if DiagnosisCheckType.CACHE_DIRECTORY in enabled_checks:
        envdir = getattr(config, "envdir", ".nox")
        cache_dir = os.path.join(envdir, ".cache") if envdir else None
        if cache_dir:
            diagnostic.check_cache_directory(cache_dir)

    _log_diagnostic_results(diagnostic, logger)

    return diagnostic


def run_session_diagnosis(session_runner: SessionRunner, config: Namespace) -> Diagnostic:
    diagnostic = Diagnostic(config)

    if not getattr(config, "diagnosis", False):
        return diagnostic

    enabled_checks = getattr(config, "session_diagnosis_checks", None)
    if enabled_checks is None:
        enabled_checks = [
            DiagnosisCheckType.VIRTUALENV,
            DiagnosisCheckType.EXTERNAL_COMMAND,
            DiagnosisCheckType.ENVIRONMENT_VARIABLE,
        ]
    else:
        enabled_checks = [DiagnosisCheckType(c) for c in enabled_checks]

    session_checks = getattr(session_runner.func, "diagnosis_checks", None)
    if session_checks is not None:
        enabled_checks = [DiagnosisCheckType(c) for c in session_checks]

    logger.session_info(f"Running diagnosis for session: {session_runner.friendly_name}")

    if DiagnosisCheckType.VIRTUALENV in enabled_checks:
        diagnostic.check_virtualenv(session_runner.envdir, session_runner.friendly_name)

    if DiagnosisCheckType.INTERPRETER in enabled_checks:
        python = session_runner.func.python
        if python and isinstance(python, str):
            diagnostic.check_interpreter_version(expected_version=python)

    _log_diagnostic_results(diagnostic, logger)

    return diagnostic


def _log_diagnostic_results(diagnostic: Diagnostic, logger: Any) -> None:
    errors = diagnostic.get_results(level=DiagnosisLevel.ERROR)
    warnings = diagnostic.get_results(level=DiagnosisLevel.WARNING)
    infos = diagnostic.get_results(level=DiagnosisLevel.INFO)

    if errors:
        logger.error(f"Diagnosis found {len(errors)} error(s):")
        for result in errors:
            result.log(logger)

    if warnings:
        logger.warning(f"Diagnosis found {len(warnings)} warning(s):")
        for result in warnings:
            result.log(logger)

    if infos and getattr(logger, "isEnabledFor", lambda x: True)(10):
        logger.info(f"Diagnosis info ({len(infos)} item(s)):")
        for result in infos:
            result.log(logger)
