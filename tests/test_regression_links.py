# Copyright 2025 The Nox Contributors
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

"""Regression tests for configuration parsing, session discovery/filtering,
execution scheduling, and reporting output links.

This file covers:
- CLI args and noxfile options merging
- Session dependency sorting and notify() dynamic append
- Parametrized session filtering results
- SessionRunner Result mapping (missing interpreter, command failed, skip, error)
- Virtualenv backend fallback decision logic
- Summary/report JSON serialization and final_reduce exit codes
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from textwrap import dedent
from typing import TYPE_CHECKING, Any
from unittest import mock

import pytest

import nox
import nox._options
import nox._option_set
import nox.command
import nox.registry
import nox.virtualenv
from nox import _options, sessions, tasks
from nox._decorators import Func
from nox.manifest import Manifest
from nox.sessions import Result, Session, SessionRunner, Status, _SessionQuit, _SessionSkip
from nox.virtualenv import (
    ALL_VENVS,
    OPTIONAL_VENVS,
    InterpreterNotFound,
    PassthroughEnv,
    ProcessEnv,
    VirtualEnv,
    get_virtualenv,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from types import ModuleType

RESOURCES = Path(__file__).parent.joinpath("resources")


def make_fake_venv(
    venv_backend: str = "virtualenv",
    bin_paths: list[str] | None = None,
) -> mock.MagicMock:
    """Create a fake VirtualEnv mock for SessionRunner tests."""
    venv = mock.MagicMock(spec=VirtualEnv)
    venv._get_env = VirtualEnv._get_env
    venv.venv_backend = venv_backend
    venv.env = {}
    venv._reused = False
    venv.bin_paths = bin_paths or ["/fake/bin"]
    venv.is_sandboxed = True
    venv.allowed_globals = ()
    return venv


class TestOptionMergingRegression:
    """Regression tests for CLI args and noxfile options merging."""

    @pytest.fixture(autouse=True)
    def reset_options(self) -> Generator[None, None, None]:
        """Reset global options between tests."""
        nox.registry.reset()
        original = nox.options
        nox.options = _options.options.noxfile_namespace()
        yield
        nox.options = original
        nox.registry.reset()

    def test_merge_sessions_from_noxfile_when_cli_empty(self, tmp_path: Path) -> None:
        """nox.options.sessions is used when CLI doesn't specify -s/-k/-t."""
        noxfile = tmp_path / "noxfile.py"
        noxfile.write_text(
            dedent("""
            import nox

            nox.options.sessions = ["unit", "lint"]

            @nox.session
            def unit(session):
                pass

            @nox.session
            def lint(session):
                pass

            @nox.session(default=False)
            def cover(session):
                pass
            """),
            encoding="utf8",
        )

        config = _options.options.namespace(
            noxfile=str(noxfile),
            sessions=None,
            keywords=None,
            tags=None,
            pythons=(),
            posargs=[],
        )

        module = tasks.load_nox_module(config)
        assert not isinstance(module, int)

        tasks.merge_noxfile_options(module, config)

        assert config.sessions == ["unit", "lint"]

        manifest = Manifest(nox.registry.get(), config)
        result = tasks.filter_manifest(manifest, config)

        assert not isinstance(result, int)
        assert len(manifest) == 2
        names = [s.name for s in manifest._queue]
        assert "unit" in names
        assert "lint" in names
        assert "cover" not in names

    def test_cli_sessions_override_noxfile_sessions(self, tmp_path: Path) -> None:
        """CLI -s takes precedence over nox.options.sessions."""
        noxfile = tmp_path / "noxfile.py"
        noxfile.write_text(
            dedent("""
            import nox

            nox.options.sessions = ["unit", "lint"]

            @nox.session
            def unit(session):
                pass

            @nox.session
            def lint(session):
                pass

            @nox.session(default=False)
            def cover(session):
                pass
            """),
            encoding="utf8",
        )

        config = _options.options.namespace(
            noxfile=str(noxfile),
            sessions=["cover"],
            keywords=None,
            tags=None,
            pythons=(),
            posargs=[],
        )

        module = tasks.load_nox_module(config)
        assert not isinstance(module, int)

        tasks.merge_noxfile_options(module, config)

        assert config.sessions == ["cover"]

        manifest = Manifest(nox.registry.get(), config)
        result = tasks.filter_manifest(manifest, config)

        assert not isinstance(result, int)
        assert len(manifest) == 1
        assert manifest._queue[0].name == "cover"

    def test_cli_keywords_override_noxfile_sessions(self, tmp_path: Path) -> None:
        """CLI -k takes precedence over nox.options.sessions."""
        noxfile = tmp_path / "noxfile.py"
        noxfile.write_text(
            dedent("""
            import nox

            nox.options.sessions = ["unit"]
            nox.options.keywords = "unused"

            @nox.session
            def unit(session):
                pass

            @nox.session
            def lint(session):
                pass
            """),
            encoding="utf8",
        )

        config = _options.options.namespace(
            noxfile=str(noxfile),
            sessions=None,
            keywords="lint",
            tags=None,
            pythons=(),
            posargs=[],
        )

        module = tasks.load_nox_module(config)
        assert not isinstance(module, int)

        tasks.merge_noxfile_options(module, config)

        manifest = Manifest(nox.registry.get(), config)
        result = tasks.filter_manifest(manifest, config)

        assert not isinstance(result, int)
        assert len(manifest) == 1
        assert manifest._queue[0].name == "lint"

    def test_reuse_venv_merge_back_compat(self) -> None:
        """--reuse-existing-virtualenvs should set reuse_venv='yes'."""
        config = _options.options.namespace(
            reuse_venv=None,
            reuse_existing_virtualenvs=True,
            no_reuse_existing_virtualenvs=False,
            noxfile=str(RESOURCES / "noxfile.py"),
        )

        nox.options = _options.options.noxfile_namespace()
        nox.options.reuse_venv = "never"
        nox.options.reuse_existing_virtualenvs = False

        _options.options.merge_namespaces(config, nox.options)

        assert config.reuse_venv == "yes"

    def test_no_reuse_override(self) -> None:
        """--no-reuse-existing-virtualenvs should override noxfile settings."""
        config = _options.options.namespace(
            reuse_venv=None,
            reuse_existing_virtualenvs=False,
            no_reuse_existing_virtualenvs=True,
            noxfile=str(RESOURCES / "noxfile.py"),
        )

        nox.options = _options.options.noxfile_namespace()
        nox.options.reuse_venv = "always"
        nox.options.reuse_existing_virtualenvs = True

        _options.options.merge_namespaces(config, nox.options)

        assert config.reuse_venv == "no"

    def test_default_venv_backend_merge(self) -> None:
        """CLI --default-venv-backend should take precedence over noxfile."""
        config = _options.options.namespace(
            default_venv_backend="uv",
            noxfile=str(RESOURCES / "noxfile.py"),
        )

        nox.options = _options.options.noxfile_namespace()
        nox.options.default_venv_backend = "virtualenv"

        _options.options.merge_namespaces(config, nox.options)

        assert config.default_venv_backend == "uv"

    def test_envdir_merge(self, tmp_path: Path) -> None:
        """CLI --envdir should take precedence over noxfile."""
        custom_envdir = str(tmp_path / "custom_env")
        config = _options.options.namespace(
            envdir=custom_envdir,
            noxfile=str(RESOURCES / "noxfile.py"),
        )

        nox.options = _options.options.noxfile_namespace()
        nox.options.envdir = ".nox"

        _options.options.merge_namespaces(config, nox.options)

        assert config.envdir == custom_envdir

    def test_flag_pair_merge_stop_on_first_error(self) -> None:
        """Test flag pair merging behavior for stop_on_first_error."""
        config = _options.options.namespace(
            stop_on_first_error=True,
            no_stop_on_first_error=False,
            noxfile=str(RESOURCES / "noxfile.py"),
        )

        nox.options = _options.options.noxfile_namespace()
        nox.options.stop_on_first_error = False

        _options.options.merge_namespaces(config, nox.options)

        assert config.stop_on_first_error is True

    def test_flag_pair_merge_disable_via_cli(self) -> None:
        """CLI --no-stop-on-first-error should override noxfile=True."""
        config = _options.options.namespace(
            stop_on_first_error=False,
            no_stop_on_first_error=True,
            noxfile=str(RESOURCES / "noxfile.py"),
        )

        nox.options = _options.options.noxfile_namespace()
        nox.options.stop_on_first_error = True

        _options.options.merge_namespaces(config, nox.options)

        assert config.stop_on_first_error is False


class TestDependencySortingAndNotify:
    """Regression tests for session dependency sorting and notify()."""

    @pytest.fixture(autouse=True)
    def reset_registry(self) -> Generator[None, None, None]:
        nox.registry.reset()
        yield
        nox.registry.reset()

    def test_basic_dependency_order(self) -> None:
        """Sessions should be sorted according to requires dependencies."""

        @nox.session
        def first(session: Session) -> None:
            pass

        @nox.session
        def second(session: Session) -> None:
            pass

        @nox.session(requires=["first", "second"])
        def third(session: Session) -> None:
            pass

        config = _options.options.namespace(
            sessions=["third"],
            posargs=[],
            pythons=(),
        )

        manifest = Manifest(nox.registry.get(), config)
        manifest.filter_by_name(["third"])
        manifest.add_dependencies()

        order = [s.name for s in manifest._queue]

        assert order.index("first") < order.index("third")
        assert order.index("second") < order.index("third")

    def test_notify_dynamically_appends(self, tmp_path: Path) -> None:
        """session.notify() should append to manifest queue during execution."""
        noxfile_path = tmp_path / "noxfile.py"

        def cover_impl(session: Session) -> None:
            session.notify("upload")

        cover_impl = Func(cover_impl, python=None)

        @nox.session
        def upload(session: Session) -> None:
            pass

        config = _options.options.namespace(
            sessions=["cover"],
            posargs=[],
            pythons=(),
            envdir="/fake/envdir",
            noxfile=str(noxfile_path),
        )

        manifest = Manifest(nox.registry.get(), config)

        for session in manifest.make_session("cover", cover_impl):
            manifest.add_session(session)

        upload_runner = None
        for s in manifest._all_sessions:
            if s.name == "upload":
                upload_runner = s
                break
        assert upload_runner is not None
        upload_runner._create_venv = mock.Mock()
        upload_runner.venv = make_fake_venv()

        manifest.filter_by_name(["cover"])

        assert len(manifest._queue) == 1
        assert "cover" in manifest
        assert "upload" not in manifest._queue

        cover_runner = manifest["cover"]
        cover_runner._create_venv = mock.Mock()
        cover_runner.venv = make_fake_venv()

        assert len(manifest._queue) == 1
        assert manifest._queue[0].name == "cover"

        cover_result = cover_runner.execute()

        assert cover_result.status == Status.SUCCESS
        assert len(manifest._queue) == 2
        assert manifest._queue[0].name == "cover"
        assert manifest._queue[1].name == "upload"

        consumed = next(manifest)
        assert consumed == cover_runner
        assert len(manifest._queue) == 1
        assert manifest._queue[0].name == "upload"

    def test_notify_with_posargs(self, tmp_path: Path) -> None:
        """notify() with posargs should set posargs only for the notified session."""
        noxfile_path = tmp_path / "noxfile.py"

        def test_impl(session: Session) -> None:
            session.notify("report", posargs=["--verbose", "--html"])

        test_impl = Func(test_impl, python=None)

        config = _options.options.namespace(
            sessions=["test"],
            posargs=["--original"],
            pythons=(),
            envdir="/fake/envdir",
            noxfile=str(noxfile_path),
        )

        @nox.session
        def report(session: Session) -> None:
            pass

        manifest = Manifest(nox.registry.get(), config)

        for session in manifest.make_session("test", test_impl):
            manifest.add_session(session)

        report_runner = None
        for s in manifest._all_sessions:
            if s.name == "report":
                report_runner = s
                break
        assert report_runner is not None
        report_runner._create_venv = mock.Mock()
        report_runner.venv = make_fake_venv()

        manifest.filter_by_name(["test"])

        test_runner = manifest["test"]
        test_runner._create_venv = mock.Mock()
        test_runner.venv = make_fake_venv()

        assert test_runner.posargs == ["--original"]
        assert report_runner.posargs == ["--original"]

        test_runner.execute()

        assert report_runner.posargs == ["--verbose", "--html"]

    def test_cyclic_dependency_raises(self) -> None:
        """Circular dependencies should raise CycleError."""

        @nox.session(requires=["second"])
        def first(session: Session) -> None:
            pass

        @nox.session(requires=["first"])
        def second(session: Session) -> None:
            pass

        config = _options.options.namespace(
            sessions=None,
            posargs=[],
            pythons=(),
        )

        manifest = Manifest(nox.registry.get(), config)

        with pytest.raises(Exception, match="dependency cycle"):
            manifest.add_dependencies()

    def test_parametrized_session_parent_dependency(self) -> None:
        """Parametrized session names should resolve to all variants via fake parent."""

        @nox.session
        @nox.parametrize("django", ["3.2", "4.0"])
        def tests(session: Session, django: str) -> None:
            pass

        @nox.session(requires=["tests"])
        def cover(session: Session) -> None:
            pass

        config = _options.options.namespace(
            sessions=["cover"],
            posargs=[],
            pythons=(),
        )

        manifest = Manifest(nox.registry.get(), config)
        manifest.filter_by_name(["cover"])
        manifest.add_dependencies()

        names = [s.name for s in manifest._queue]

        assert "tests" in names
        assert "cover" in names
        assert names.index("tests") < names.index("cover")

        tests_count = sum(1 for s in manifest._all_sessions if s.name == "tests")
        assert tests_count == 2


class TestParametrizedSessionFiltering:
    """Regression tests for parametrized session filtering results."""

    @pytest.fixture(autouse=True)
    def reset_registry(self) -> Generator[None, None, None]:
        nox.registry.reset()
        yield
        nox.registry.reset()

    def test_filter_by_parametrized_name(self) -> None:
        """Filter by base name should select all parametrized variants."""

        @nox.session
        @nox.parametrize("lib", ["a", "b", "c"])
        def test(session: Session, lib: str) -> None:
            pass

        config = _options.options.namespace(
            sessions=["test"],
            posargs=[],
            pythons=(),
        )

        manifest = Manifest(nox.registry.get(), config)
        manifest.filter_by_name(["test"])

        assert len(manifest._queue) == 3
        names = {s.name for s in manifest._queue}
        assert names == {"test"}

    def test_filter_by_python_version(self) -> None:
        """Filter by -p should select only matching python parametrizations."""

        @nox.session(python=["3.9", "3.10", "3.11"])
        def test(session: Session) -> None:
            pass

        config = _options.options.namespace(
            sessions=None,
            pythons=["3.10"],
            keywords=None,
            tags=None,
            posargs=[],
        )

        manifest = Manifest(nox.registry.get(), config)
        manifest.filter_by_default()
        manifest.filter_by_python_interpreter(["3.10"])

        assert len(manifest._queue) == 1
        assert manifest._queue[0].func.python == "3.10"

    def test_filter_by_signature(self) -> None:
        """Filter by full signature should select only that variant."""

        @nox.session
        @nox.parametrize("lib,ver", [("a", "1"), ("b", "2")])
        def test(session: Session, lib: str, ver: str) -> None:
            pass

        config = _options.options.namespace(
            sessions=['test(lib="a", ver="1")'],
            posargs=[],
            pythons=(),
        )

        manifest = Manifest(nox.registry.get(), config)
        result = tasks.filter_manifest(manifest, config)

        assert not isinstance(result, int)
        assert len(manifest._queue) == 1
        first = manifest._queue[0]
        assert first.func.python is None
        call_spec = getattr(first.func, "call_spec", {})
        assert call_spec.get("lib") == "a" or "a" in str(first.signatures)

    def test_filter_by_keywords_with_parametrize(self) -> None:
        """-k filter should match against parametrized signatures."""

        @nox.session
        @nox.parametrize("backend", ["sqlite", "postgres", "mysql"])
        def test(session: Session, backend: str) -> None:
            pass

        config = _options.options.namespace(
            sessions=None,
            keywords="postgres",
            tags=None,
            pythons=(),
            posargs=[],
        )

        manifest = Manifest(nox.registry.get(), config)
        result = tasks.filter_manifest(manifest, config)

        assert not isinstance(result, int)
        assert len(manifest._queue) == 1
        sigs = manifest._queue[0].signatures
        assert any("postgres" in str(s) for s in sigs)

    def test_extra_pythons_expands_session(self) -> None:
        """--extra-python should add python versions to existing parametrization."""

        @nox.session(python=["3.9"])
        def test(session: Session) -> None:
            pass

        config = _options.options.namespace(
            sessions=None,
            extra_pythons=["3.10", "3.11"],
            force_pythons=None,
            pythons=(),
            posargs=[],
        )

        manifest = Manifest(nox.registry.get(), config)

        pythons_used = [s.func.python for s in manifest._all_sessions]
        assert "3.9" in pythons_used
        assert "3.10" in pythons_used
        assert "3.11" in pythons_used

    def test_filter_by_tags_on_parametrized(self) -> None:
        """Tags should work on parametrized sessions."""

        @nox.session(tags=["unit"])
        @nox.parametrize("case", [1, 2])
        def test(session: Session, case: int) -> None:
            pass

        config = _options.options.namespace(
            sessions=None,
            tags=["unit"],
            pythons=(),
            posargs=[],
        )

        manifest = Manifest(nox.registry.get(), config)
        result = tasks.filter_manifest(manifest, config)

        assert not isinstance(result, int)
        assert len(manifest._queue) == 2


class TestSessionRunnerResultMapping:
    """Regression tests for SessionRunner.execute() Result mappings."""

    def make_runner(
        self,
        func: Callable[[Session], None] | None = None,
        python: str | None = None,
        venv_backend: str | None = None,
        tmp_path: Path | None = None,
    ) -> SessionRunner:
        def default_func(session: Session) -> None:
            pass

        actual_func = Func(func or default_func, python=python, venv_backend=venv_backend)
        noxfile_path = tmp_path / "noxfile.py" if tmp_path else Path(__file__)
        return SessionRunner(
            name="test",
            signatures=["test"],
            func=actual_func,
            global_config=_options.options.namespace(
                noxfile=str(noxfile_path),
                envdir="/fake/envdir",
                posargs=[],
                reuse_venv="no",
                error_on_missing_interpreters=False,
            ),
            manifest=mock.create_autospec(Manifest),
        )

    def test_result_success(self, tmp_path: Path) -> None:
        """Successful session should map to Status.SUCCESS."""
        runner = self.make_runner(tmp_path=tmp_path)
        runner._create_venv = mock.Mock()
        runner.venv = make_fake_venv()

        result = runner.execute()

        assert result.status == Status.SUCCESS
        assert bool(result) is True
        assert result.reason is None

    def test_result_skip_via_session_skip(self, tmp_path: Path) -> None:
        """session.skip() should map to Status.SKIPPED."""

        def do_skip(session: Session) -> None:
            session.skip("Not relevant here")

        runner = self.make_runner(func=do_skip, tmp_path=tmp_path)
        runner._create_venv = mock.Mock()
        runner.venv = make_fake_venv()

        result = runner.execute()

        assert result.status == Status.SKIPPED
        assert bool(result) is True
        assert result.reason == "Not relevant here"

    def test_result_aborted_via_session_error(self, tmp_path: Path) -> None:
        """session.error() should map to Status.ABORTED."""

        def do_error(session: Session) -> None:
            session.error("Fatal condition")

        runner = self.make_runner(func=do_error, tmp_path=tmp_path)
        runner._create_venv = mock.Mock()
        runner.venv = make_fake_venv()

        result = runner.execute()

        assert result.status == Status.ABORTED
        assert bool(result) is False
        assert result.reason == "Fatal condition"

    def test_result_failed_command_failed(self, tmp_path: Path) -> None:
        """nox.command.CommandFailed should map to Status.FAILED."""

        def do_run_fail(session: Session) -> None:
            raise nox.command.CommandFailed()

        runner = self.make_runner(func=do_run_fail, tmp_path=tmp_path)
        runner._create_venv = mock.Mock()
        runner.venv = make_fake_venv()

        result = runner.execute()

        assert result.status == Status.FAILED
        assert bool(result) is False

    def test_result_skip_missing_interpreter_non_ci(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Missing interpreter (non-CI) should map to Status.SKIPPED with warning."""
        monkeypatch.delenv("CI", raising=False)

        runner = self.make_runner(python="99.0", tmp_path=tmp_path)
        runner._create_venv = mock.Mock(
            side_effect=InterpreterNotFound("python99.0")
        )
        runner.venv = None

        result = runner.execute()

        assert result.status == Status.SKIPPED
        assert bool(result) is True
        assert "python99.0" in str(result.reason)

    def test_result_failed_missing_interpreter_ci(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Missing interpreter on CI should map to Status.FAILED."""
        monkeypatch.setenv("CI", "True")

        runner = self.make_runner(python="99.0", tmp_path=tmp_path)
        runner.global_config.error_on_missing_interpreters = True
        runner._create_venv = mock.Mock(
            side_effect=InterpreterNotFound("python99.0")
        )
        runner.venv = None

        result = runner.execute()

        assert result.status == Status.FAILED
        assert bool(result) is False

    def test_result_aborted_dependency_failed(self, tmp_path: Path) -> None:
        """Failed prerequisite session should map to Status.ABORTED."""

        def empty(session: Session) -> None:
            pass

        noxfile_path = tmp_path / "noxfile.py"
        config = _options.options.namespace(
            noxfile=str(noxfile_path),
            envdir="/fake/envdir",
            posargs=[],
            reuse_venv="no",
        )

        runner = SessionRunner(
            name="dependent",
            signatures=["dependent"],
            func=Func(empty, requires=["prereq"]),
            global_config=config,
            manifest=mock.create_autospec(Manifest),
        )

        prereq_runner = SessionRunner(
            name="prereq",
            signatures=["prereq"],
            func=Func(empty),
            global_config=config,
            manifest=mock.create_autospec(Manifest),
        )
        prereq_result = Result(prereq_runner, Status.FAILED)
        prereq_runner.result = prereq_result

        runner.manifest = mock.MagicMock()
        sessions_by_id = {"prereq": prereq_runner}
        runner.manifest.all_sessions_by_signature = sessions_by_id
        runner.manifest.parametrized_sessions_by_name = {}

        runner._create_venv = mock.Mock()
        runner.venv = make_fake_venv()

        result = runner.execute()

        assert result.status == Status.ABORTED
        assert bool(result) is False
        assert result.reason
        assert "prereq" in result.reason

    def test_result_failed_generic_exception(self, tmp_path: Path) -> None:
        """Unhandled exception in session should map to Status.FAILED."""

        def raise_exception(session: Session) -> None:
            raise ValueError("Something went wrong")

        runner = self.make_runner(func=raise_exception, tmp_path=tmp_path)
        runner._create_venv = mock.Mock()
        runner.venv = make_fake_venv()

        result = runner.execute()

        assert result.status == Status.FAILED
        assert bool(result) is False


class TestVirtualenvBackendFallback:
    """Regression tests for get_virtualenv() fallback decision logic."""

    @pytest.fixture(autouse=True)
    def mock_venv_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Patch OPTIONAL_VENVS to control available backends."""
        self._original_optional = dict(OPTIONAL_VENVS)
        self._original_all = dict(ALL_VENVS)

    def test_fallback_uv_to_virtualenv_when_uv_missing(self) -> None:
        """'uv|virtualenv' should select virtualenv when uv is not available."""
        with mock.patch.dict(
            "nox.virtualenv.OPTIONAL_VENVS", {"uv": False, "conda": False, "mamba": False, "micromamba": False}
        ):
            venv = get_virtualenv(
                "uv",
                "virtualenv",
                download_python="auto",
                envdir="/fake/envdir/test",
                reuse_existing=False,
                interpreter=None,
            )

            assert isinstance(venv, VirtualEnv)
            assert venv.venv_backend == "virtualenv"

    def test_fallback_uses_first_available(self) -> None:
        """Should use first available backend in the chain."""
        with mock.patch.dict(
            "nox.virtualenv.OPTIONAL_VENVS", {"uv": True, "conda": False, "mamba": False, "micromamba": False}
        ):
            venv = get_virtualenv(
                "uv",
                "virtualenv",
                download_python="auto",
                envdir="/fake/envdir/test",
                reuse_existing=False,
                interpreter=None,
            )

            assert isinstance(venv, VirtualEnv)
            assert venv.venv_backend == "uv"

    def test_fallback_none_optionals_raises(self) -> None:
        """Should raise if only optional backends are specified and none are available."""
        with mock.patch.dict(
            "nox.virtualenv.OPTIONAL_VENVS", {"uv": False, "conda": False, "mamba": False, "micromamba": False}
        ):
            with pytest.raises(ValueError, match="No backends present"):
                get_virtualenv(
                    "uv",
                    "conda",
                    download_python="auto",
                    envdir="/fake/envdir/test",
                    reuse_existing=False,
                    interpreter=None,
                )

    def test_fallback_non_optional_in_middle_raises(self) -> None:
        """Should raise if non-optional backend appears before last position."""
        with pytest.raises(ValueError, match="Only optional backends"):
            get_virtualenv(
                "venv",
                "virtualenv",
                download_python="auto",
                envdir="/fake/envdir/test",
                reuse_existing=False,
                interpreter=None,
            )

    def test_fallback_unknown_backend_raises(self) -> None:
        """Should raise for unknown backend."""
        with pytest.raises(ValueError, match="Expected venv_backend"):
            get_virtualenv(
                "unknown",
                download_python="auto",
                envdir="/fake/envdir/test",
                reuse_existing=False,
                interpreter=None,
            )

    def test_interpreter_false_uses_passthrough(self) -> None:
        """interpreter=False should use PassthroughEnv regardless of backend."""
        venv = get_virtualenv(
            "virtualenv",
            download_python="auto",
            envdir="/fake/envdir/test",
            reuse_existing=False,
            interpreter=False,
        )

        assert isinstance(venv, PassthroughEnv)
        assert venv.venv_backend == "none"

    def test_backend_none_uses_passthrough(self) -> None:
        """backend='none' should use PassthroughEnv."""
        venv = get_virtualenv(
            "none",
            download_python="auto",
            envdir="/fake/envdir/test",
            reuse_existing=False,
            interpreter=None,
        )

        assert isinstance(venv, PassthroughEnv)
        assert venv.venv_backend == "none"


class TestReportSerializationAndFinalReduce:
    """Regression tests for JSON report fields and final_reduce exit codes."""

    def make_result(
        self, status: Status, name: str = "test_session", reason: str | None = None
    ) -> Result:
        """Create a Result with minimal mocked SessionRunner."""
        runner = mock.MagicMock(spec=SessionRunner)
        runner.name = name
        runner.friendly_name = name
        runner.signatures = [name]
        runner.func = mock.MagicMock()
        runner.func.call_spec = {}

        return Result(runner, status, reason=reason, duration=1.234)

    def test_result_serialize_success(self) -> None:
        """Result.serialize() should produce expected JSON structure."""
        result = self.make_result(Status.SUCCESS, name="test-ok")

        serialized = result.serialize()

        assert serialized["name"] == "test-ok"
        assert serialized["result"] == "success"
        assert serialized["result_code"] == 1
        assert serialized["signatures"] == ["test-ok"]
        assert serialized["duration"] == 1.234
        assert "args" in serialized

    def test_result_serialize_all_statuses(self) -> None:
        """All status values should serialize correctly."""
        for status in Status:
            result = self.make_result(status)
            serialized = result.serialize()

            assert serialized["result"] == status.name.lower()
            assert serialized["result_code"] == status.value

    def test_report_json_structure(self, tmp_path: Path) -> None:
        """create_report should write expected JSON structure."""
        report_path = str(tmp_path / "report.json")

        results = [
            self.make_result(Status.SUCCESS, name="unit"),
            self.make_result(Status.FAILED, name="lint"),
            self.make_result(Status.SKIPPED, name="cover", reason="No changes"),
        ]

        config = _options.options.namespace(report=report_path)
        tasks.create_report(results, config)

        with open(report_path, encoding="utf8") as f:
            report_data = json.load(f)

        assert report_data["result"] == 0
        assert len(report_data["sessions"]) == 3

        sessions_by_name = {s["name"]: s for s in report_data["sessions"]}

        assert sessions_by_name["unit"]["result"] == "success"
        assert sessions_by_name["unit"]["result_code"] == 1

        assert sessions_by_name["lint"]["result"] == "failed"
        assert sessions_by_name["lint"]["result_code"] == 0

        assert sessions_by_name["cover"]["result"] == "skipped"
        assert sessions_by_name["cover"]["result_code"] == 2

    def test_final_reduce_all_success(self) -> None:
        """All successful results should return exit code 0."""
        results = [
            self.make_result(Status.SUCCESS),
            self.make_result(Status.SKIPPED),
        ]

        config = argparse.Namespace()
        exit_code = tasks.final_reduce(results, config)

        assert exit_code == 0

    def test_final_reduce_with_failure(self) -> None:
        """Any failure/abort should return exit code 1."""
        for bad_status in (Status.FAILED, Status.ABORTED):
            results = [
                self.make_result(Status.SUCCESS),
                self.make_result(bad_status),
                self.make_result(Status.SKIPPED),
            ]

            config = argparse.Namespace()
            exit_code = tasks.final_reduce(results, config)

            assert exit_code == 1

    def test_final_reduce_empty_list(self) -> None:
        """Empty results list is considered success (nothing failed)."""
        config = argparse.Namespace()
        exit_code = tasks.final_reduce([], config)

        assert exit_code == 0

    def test_summary_logs_multiple_sessions(
        self, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
    ) -> None:
        """print_summary should log results when >1 session."""
        results = [
            self.make_result(Status.SUCCESS, name="unit"),
            self.make_result(Status.FAILED, name="lint"),
            self.make_result(Status.SKIPPED, name="cover", reason="reason"),
        ]

        config = argparse.Namespace()

        with mock.patch.object(Result, "log") as mock_log:
            tasks.print_summary(results, config)

            assert mock_log.call_count == 3

            calls = mock_log.call_args_list
            assert "* unit: success" in calls[0][0][0]
            assert "* lint: failed" in calls[1][0][0]
            assert "* cover: skipped (reason)" in calls[2][0][0]

    def test_summary_noop_single_session(self) -> None:
        """print_summary should be a no-op for single session."""
        results = [self.make_result(Status.SUCCESS, name="unit")]
        config = argparse.Namespace()

        with mock.patch.object(Result, "log") as mock_log:
            returned = tasks.print_summary(results, config)
            mock_log.assert_not_called()

        assert returned is results

    def test_report_none_noop(self) -> None:
        """create_report is no-op when config.report is None."""
        results = [self.make_result(Status.SUCCESS)]
        config = _options.options.namespace(report=None)

        with mock.patch("builtins.open") as mock_open:
            returned = tasks.create_report(results, config)
            mock_open.assert_not_called()

        assert returned is results

    def test_result_bool_matches_status_value(self) -> None:
        """Result.__bool__ uses status.value > 0."""
        for status in Status:
            result = self.make_result(status)
            expected = status.value > 0

            assert bool(result) == expected
