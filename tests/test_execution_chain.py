# Copyright 2025 The nox contributors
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

import argparse
import copy
import json
import os
import sys
import typing
from pathlib import Path
from textwrap import dedent
from unittest import mock

import pytest

import nox
import nox._decorators
import nox.command
import nox.manifest
import nox.sessions
import nox.tasks
import nox.virtualenv
from nox import _options
from nox.manifest import Manifest
from nox.sessions import Result, Status

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Generator

RESOURCES = Path(__file__).parent.joinpath("resources")


def session_func_raw() -> None:
    pass


session_func = typing.cast("nox._decorators.Func", session_func_raw)
session_func.python = None
session_func.venv_backend = None
session_func.should_warn = {}
session_func.tags = []
session_func.default = True
session_func.requires = []


def _create_mock_session_func(
    python: str | None = None,
    venv_backend: str | None = None,
    tags: list[str] | None = None,
    reuse_venv: bool | None = None,
) -> typing.Any:
    func = mock.Mock(spec=["python", "venv_backend", "tags", "reuse_venv", "call_spec", "should_warn", "default", "requires", "download_python", "venv_params"])
    func.python = python
    func.venv_backend = venv_backend
    func.tags = tags or []
    func.reuse_venv = reuse_venv
    func.call_spec = {}
    func.should_warn = {}
    func.default = True
    func.requires = []
    func.download_python = None
    func.venv_params = []
    return func


class TestCLIAndNoxfileOptionsMerge:
    def test_cli_reuse_venv_never_takes_precedence(
        self, tmp_path: Path
    ) -> None:
        noxfile_content = dedent("""
            import nox
            nox.options.reuse_venv = "yes"

            @nox.session(py=False)
            def test(unused_session):
                pass
        """)
        noxfile = tmp_path / "noxfile.py"
        noxfile.write_text(noxfile_content, encoding="utf-8")

        config = _options.options.namespace(
            noxfile=str(noxfile),
            reuse_venv="never",
            posargs=[],
        )

        nox_module = nox.tasks.load_nox_module(config)
        assert not isinstance(nox_module, int)

        nox.tasks.merge_noxfile_options(nox_module, config)

        assert config.reuse_venv == "never"

    def test_cli_no_reuse_takes_precedence(
        self, tmp_path: Path
    ) -> None:
        noxfile_content = dedent("""
            import nox
            nox.options.reuse_existing_virtualenvs = True

            @nox.session(py=False)
            def test(unused_session):
                pass
        """)
        noxfile = tmp_path / "noxfile.py"
        noxfile.write_text(noxfile_content, encoding="utf-8")

        config = _options.options.namespace(
            noxfile=str(noxfile),
            reuse_venv=None,
            no_reuse_existing_virtualenvs=True,
            reuse_existing_virtualenvs=False,
            posargs=[],
        )

        nox_module = nox.tasks.load_nox_module(config)
        assert not isinstance(nox_module, int)

        nox.tasks.merge_noxfile_options(nox_module, config)

        assert config.reuse_venv == "no"

    def test_noxfile_options_when_cli_not_set(
        self, tmp_path: Path
    ) -> None:
        noxfile_content = dedent("""
            import nox
            nox.options.reuse_venv = "yes"

            @nox.session(py=False)
            def test(unused_session):
                pass
        """)
        noxfile = tmp_path / "noxfile.py"
        noxfile.write_text(noxfile_content, encoding="utf-8")

        config = _options.options.namespace(
            noxfile=str(noxfile),
            reuse_venv=None,
            posargs=[],
        )

        nox_module = nox.tasks.load_nox_module(config)
        assert not isinstance(nox_module, int)

        nox.tasks.merge_noxfile_options(nox_module, config)

        assert config.reuse_venv == "yes"

    def test_options_merge_with_python_filter(
        self, tmp_path: Path
    ) -> None:
        noxfile_content = dedent("""
            import nox
            nox.options.pythons = ["3.11", "3.12"]

            @nox.session(py=False)
            def test(unused_session):
                pass
        """)
        noxfile = tmp_path / "noxfile.py"
        noxfile.write_text(noxfile_content, encoding="utf-8")

        config = _options.options.namespace(
            noxfile=str(noxfile),
            pythons=None,
            sessions=None,
            keywords=None,
            tags=None,
            posargs=[],
        )

        nox_module = nox.tasks.load_nox_module(config)
        assert not isinstance(nox_module, int)

        nox.tasks.merge_noxfile_options(nox_module, config)

        assert config.pythons == ["3.11", "3.12"]

    def test_stop_on_first_error_merge_cli_takes_precedence(
        self, tmp_path: Path
    ) -> None:
        noxfile_content = dedent("""
            import nox
            nox.options.stop_on_first_error = True

            @nox.session(py=False)
            def test(unused_session):
                pass
        """)
        noxfile = tmp_path / "noxfile.py"
        noxfile.write_text(noxfile_content, encoding="utf-8")

        config = _options.options.namespace(
            noxfile=str(noxfile),
            stop_on_first_error=True,
            no_stop_on_first_error=True,
            posargs=[],
        )

        nox_module = nox.tasks.load_nox_module(config)
        assert not isinstance(nox_module, int)

        nox.tasks.merge_noxfile_options(nox_module, config)

        assert config.stop_on_first_error is False


class TestManifestParametrizationAndFiltering:
    def test_parametrized_session_expansion(self) -> None:
        @nox.session
        @nox.parametrize("version", ["1.0", "2.0", "3.0"])
        def my_session(session: nox.Session, version: str) -> None:
            pass

        config = _options.options.namespace(
            sessions=None, pythons=(), keywords=(), tags=None, posargs=[]
        )

        manifest = nox.manifest.Manifest({"my_session": my_session}, config)

        assert len(manifest) == 3
        session_names = [s.friendly_name for s in manifest]
        assert "my_session(version='1.0')" in session_names
        assert "my_session(version='2.0')" in session_names
        assert "my_session(version='3.0')" in session_names

    def test_filter_by_name(self) -> None:
        @nox.session
        def foo() -> None:
            pass

        @nox.session
        def bar() -> None:
            pass

        config = _options.options.namespace(
            sessions=("foo",), pythons=(), keywords=(), tags=None, posargs=[]
        )

        manifest = nox.manifest.Manifest({"foo": foo, "bar": bar}, config)
        result = nox.tasks.filter_manifest(manifest, config)

        assert result is manifest
        assert len(manifest) == 1
        assert "foo" in manifest

    def test_filter_by_python_version(self) -> None:
        @nox.session(python="3.11")
        def py311() -> None:
            pass

        @nox.session(python="3.12")
        def py312() -> None:
            pass

        config = _options.options.namespace(
            sessions=None, pythons=("3.11",), keywords=(), tags=None, posargs=[]
        )

        manifest = nox.manifest.Manifest(
            {"py311": py311, "py312": py312}, config
        )
        result = nox.tasks.filter_manifest(manifest, config)

        assert result is manifest
        assert len(manifest) == 1
        assert "py311" in manifest

    def test_filter_by_keywords(self) -> None:
        @nox.session
        def test_unit() -> None:
            pass

        @nox.session
        def test_integration() -> None:
            pass

        @nox.session
        def lint() -> None:
            pass

        config = _options.options.namespace(
            sessions=None, pythons=(), keywords="test", tags=None, posargs=[]
        )

        manifest = nox.manifest.Manifest(
            {"test_unit": test_unit, "test_integration": test_integration, "lint": lint},
            config,
        )
        result = nox.tasks.filter_manifest(manifest, config)

        assert result is manifest
        assert len(manifest) == 2

    def test_filter_by_tags(self) -> None:
        @nox.session(tags=["unit"])
        def test_unit() -> None:
            pass

        @nox.session(tags=["integration"])
        def test_integration() -> None:
            pass

        @nox.session(tags=["lint"])
        def lint() -> None:
            pass

        config = _options.options.namespace(
            sessions=None, pythons=(), keywords=(), tags=["unit"], posargs=[]
        )

        manifest = nox.manifest.Manifest(
            {"test_unit": test_unit, "test_integration": test_integration, "lint": lint},
            config,
        )
        result = nox.tasks.filter_manifest(manifest, config)

        assert result is manifest
        assert len(manifest) == 1
        assert "test_unit" in manifest


class TestVirtualenvBackendSelection:
    def test_default_virtualenv_backend(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(
            nox.virtualenv.OPTIONAL_VENVS,
            "uv",
            False,
        )
        monkeypatch.setitem(
            nox.virtualenv.OPTIONAL_VENVS,
            "conda",
            False,
        )

        with mock.patch(
            "nox.virtualenv.VirtualEnv.create", autospec=True
        ) as mock_create:
            venv = nox.virtualenv.get_virtualenv(
                "virtualenv",
                download_python="auto",
                envdir="/tmp/test",
                reuse_existing=False,
            )

            assert isinstance(venv, nox.virtualenv.VirtualEnv)
            assert venv.venv_backend == "virtualenv"

    def test_venv_backend(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with mock.patch(
            "nox.virtualenv.VirtualEnv.create", autospec=True
        ) as mock_create:
            venv = nox.virtualenv.get_virtualenv(
                "venv",
                download_python="auto",
                envdir="/tmp/test",
                reuse_existing=False,
            )

            assert isinstance(venv, nox.virtualenv.VirtualEnv)
            assert venv.venv_backend == "venv"

    def test_none_backend(self) -> None:
        venv = nox.virtualenv.get_virtualenv(
            "none",
            download_python="auto",
            envdir="/tmp/test",
            reuse_existing=False,
        )

        assert isinstance(venv, nox.virtualenv.PassthroughEnv)

    def test_fallback_optional_backend(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            nox.virtualenv,
            "OPTIONAL_VENVS",
            {"conda": False, "mamba": False, "micromamba": False, "uv": False},
        )

        with mock.patch(
            "nox.virtualenv.VirtualEnv.create", autospec=True
        ) as mock_create:
            venv = nox.virtualenv.get_virtualenv(
                "conda",
                "uv",
                "venv",
                download_python="auto",
                envdir="/tmp/test",
                reuse_existing=False,
            )

            assert isinstance(venv, nox.virtualenv.VirtualEnv)
            assert venv.venv_backend == "venv"

    def test_fallback_no_available_backends(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            nox.virtualenv,
            "OPTIONAL_VENVS",
            {"conda": False, "mamba": False, "micromamba": False, "uv": False},
        )

        with pytest.raises(ValueError, match="No backends present"):
            nox.virtualenv.get_virtualenv(
                "conda",
                "uv",
                download_python="auto",
                envdir="/tmp/test",
                reuse_existing=False,
            )

    def test_non_optional_backend_cannot_fallback(self) -> None:
        with pytest.raises(
            ValueError, match="Only optional backends.*may have a fallback"
        ):
            nox.virtualenv.get_virtualenv(
                "venv",
                "uv",
                download_python="auto",
                envdir="/tmp/test",
                reuse_existing=False,
            )

    def test_invalid_backend(self) -> None:
        with pytest.raises(ValueError, match="Expected venv_backend one of"):
            nox.virtualenv.get_virtualenv(
                "invalid_backend",
                download_python="auto",
                envdir="/tmp/test",
                reuse_existing=False,
            )


class TestSessionRunnerReuseVenvDecision:
    def test_reuse_venv_always(self) -> None:
        func = _create_mock_session_func(reuse_venv=None)

        config = _options.options.namespace(
            reuse_venv="always",
            noxfile="noxfile.py",
            envdir="/tmp/env",
            posargs=[],
        )
        manifest = mock.create_autospec(nox.manifest.Manifest)

        runner = nox.sessions.SessionRunner(
            name="test",
            signatures=["test"],
            func=func,
            global_config=config,
            manifest=manifest,
        )

        assert runner.reuse_existing_venv() is True

    def test_reuse_venv_never(self) -> None:
        func = _create_mock_session_func(reuse_venv=True)

        config = _options.options.namespace(
            reuse_venv="never",
            noxfile="noxfile.py",
            envdir="/tmp/env",
            posargs=[],
        )
        manifest = mock.create_autospec(nox.manifest.Manifest)

        runner = nox.sessions.SessionRunner(
            name="test",
            signatures=["test"],
            func=func,
            global_config=config,
            manifest=manifest,
        )

        assert runner.reuse_existing_venv() is False

    def test_reuse_venv_yes_with_func_true(self) -> None:
        func = _create_mock_session_func(reuse_venv=True)

        config = _options.options.namespace(
            reuse_venv="yes",
            noxfile="noxfile.py",
            envdir="/tmp/env",
            posargs=[],
        )
        manifest = mock.create_autospec(nox.manifest.Manifest)

        runner = nox.sessions.SessionRunner(
            name="test",
            signatures=["test"],
            func=func,
            global_config=config,
            manifest=manifest,
        )

        assert runner.reuse_existing_venv() is True

    def test_reuse_venv_yes_with_func_false(self) -> None:
        func = _create_mock_session_func(reuse_venv=False)

        config = _options.options.namespace(
            reuse_venv="yes",
            noxfile="noxfile.py",
            envdir="/tmp/env",
            posargs=[],
        )
        manifest = mock.create_autospec(nox.manifest.Manifest)

        runner = nox.sessions.SessionRunner(
            name="test",
            signatures=["test"],
            func=func,
            global_config=config,
            manifest=manifest,
        )

        assert runner.reuse_existing_venv() is False

    def test_reuse_venv_no_with_func_true(self) -> None:
        func = _create_mock_session_func(reuse_venv=True)

        config = _options.options.namespace(
            reuse_venv="no",
            noxfile="noxfile.py",
            envdir="/tmp/env",
            posargs=[],
        )
        manifest = mock.create_autospec(nox.manifest.Manifest)

        runner = nox.sessions.SessionRunner(
            name="test",
            signatures=["test"],
            func=func,
            global_config=config,
            manifest=manifest,
        )

        assert runner.reuse_existing_venv() is True

    def test_reuse_venv_no_with_func_false(self) -> None:
        func = _create_mock_session_func(reuse_venv=False)

        config = _options.options.namespace(
            reuse_venv="no",
            noxfile="noxfile.py",
            envdir="/tmp/env",
            posargs=[],
        )
        manifest = mock.create_autospec(nox.manifest.Manifest)

        runner = nox.sessions.SessionRunner(
            name="test",
            signatures=["test"],
            func=func,
            global_config=config,
            manifest=manifest,
        )

        assert runner.reuse_existing_venv() is False

    def test_reuse_venv_invalid_value(self) -> None:
        func = _create_mock_session_func(reuse_venv=None)

        config = _options.options.namespace(
            reuse_venv="invalid",
            noxfile="noxfile.py",
            envdir="/tmp/env",
            posargs=[],
        )
        manifest = mock.create_autospec(nox.manifest.Manifest)

        runner = nox.sessions.SessionRunner(
            name="test",
            signatures=["test"],
            func=func,
            global_config=config,
            manifest=manifest,
        )

        with pytest.raises(AttributeError, match="reuse_venv must be set to"):
            runner.reuse_existing_venv()


class TestCommandFailedSemantics:
    def test_command_default_success_code(self) -> None:
        with mock.patch("nox.command.popen") as mock_popen:
            mock_popen.return_value = (0, "output")
            with mock.patch("nox.command.which", return_value="/bin/echo"):
                result = nox.command.run(["echo", "hello"], silent=False)

                assert result is True

    def test_command_non_zero_exit_code_fails(self) -> None:
        with mock.patch("nox.command.popen") as mock_popen:
            mock_popen.return_value = (1, "error output")
            with mock.patch("nox.command.which", return_value="/bin/echo"):
                with pytest.raises(nox.command.CommandFailed):
                    nox.command.run(["echo", "hello"], silent=False)

    def test_command_custom_success_codes(self) -> None:
        with mock.patch("nox.command.popen") as mock_popen:
            mock_popen.return_value = (1, "expected output")
            with mock.patch("nox.command.which", return_value="/bin/echo"):
                result = nox.command.run(
                    ["echo", "hello"], silent=False, success_codes=[0, 1]
                )

                assert result is True

    def test_command_custom_success_codes_fails(self) -> None:
        with mock.patch("nox.command.popen") as mock_popen:
            mock_popen.return_value = (2, "unexpected error")
            with mock.patch("nox.command.which", return_value="/bin/echo"):
                with pytest.raises(nox.command.CommandFailed):
                    nox.command.run(
                        ["echo", "hello"], silent=False, success_codes=[0, 1]
                    )

    def test_command_silent_returns_output(self) -> None:
        with mock.patch("nox.command.popen") as mock_popen:
            mock_popen.return_value = (0, "test output")
            with mock.patch("nox.command.which", return_value="/bin/echo"):
                result = nox.command.run(["echo", "hello"], silent=True)

                assert result == "test output"


class TestResultSerializeAndReport:
    def test_result_serialize_success(self) -> None:
        session = mock.Mock(spec=["name", "signatures", "func"])
        session.name = "my_session"
        session.signatures = ["my_session(python='3.11')"]
        session.func.call_spec = {"python": "3.11"}

        result = nox.sessions.Result(
            session=session,
            status=nox.sessions.Status.SUCCESS,
            duration=1.5,
        )

        serialized = result.serialize()

        assert serialized == {
            "name": "my_session",
            "signatures": ["my_session(python='3.11')"],
            "result": "success",
            "result_code": 1,
            "args": {"python": "3.11"},
            "duration": 1.5,
        }

    def test_result_serialize_failed(self) -> None:
        session = mock.Mock(spec=["name", "signatures", "func"])
        session.name = "my_session"
        session.signatures = ["my_session"]
        session.func.call_spec = {}

        result = nox.sessions.Result(
            session=session,
            status=nox.sessions.Status.FAILED,
            reason="Command failed",
            duration=0.5,
        )

        serialized = result.serialize()

        assert serialized["result"] == "failed"
        assert serialized["result_code"] == 0

    def test_result_serialize_skipped(self) -> None:
        session = mock.Mock(spec=["name", "signatures", "func"])
        session.name = "my_session"
        session.signatures = ["my_session"]
        session.func.call_spec = {}

        result = nox.sessions.Result(
            session=session,
            status=nox.sessions.Status.SKIPPED,
            reason="Python version not found",
            duration=0.1,
        )

        serialized = result.serialize()

        assert serialized["result"] == "skipped"
        assert serialized["result_code"] == 2

    def test_result_serialize_aborted(self) -> None:
        session = mock.Mock(spec=["name", "signatures", "func"])
        session.name = "my_session"
        session.signatures = ["my_session"]
        session.func.call_spec = {}

        result = nox.sessions.Result(
            session=session,
            status=nox.sessions.Status.ABORTED,
            reason="Prerequisite failed",
            duration=0.0,
        )

        serialized = result.serialize()

        assert serialized["result"] == "aborted"
        assert serialized["result_code"] == -1

    def test_result_bool_evaluation(self) -> None:
        session = mock.Mock(spec=["name", "signatures", "func"])
        session.name = "test"
        session.signatures = ["test"]
        session.func.call_spec = {}

        success_result = nox.sessions.Result(
            session=session, status=Status.SUCCESS
        )
        failed_result = nox.sessions.Result(
            session=session, status=Status.FAILED
        )
        skipped_result = nox.sessions.Result(
            session=session, status=Status.SKIPPED
        )
        aborted_result = nox.sessions.Result(
            session=session, status=Status.ABORTED
        )

        assert bool(success_result) is True
        assert bool(failed_result) is False
        assert bool(skipped_result) is True
        assert bool(aborted_result) is False


class TestFinalReduceExitCode:
    def test_final_reduce_all_success(self) -> None:
        config = mock.Mock()

        mock_session = mock.Mock()
        success_result = nox.sessions.Result(
            session=mock_session, status=Status.SUCCESS
        )

        exit_code = nox.tasks.final_reduce([success_result, success_result], config)

        assert exit_code == 0

    def test_final_reduce_with_failure(self) -> None:
        config = mock.Mock()

        mock_session = mock.Mock()
        success_result = nox.sessions.Result(
            session=mock_session, status=Status.SUCCESS
        )
        failed_result = nox.sessions.Result(
            session=mock_session, status=Status.FAILED
        )

        exit_code = nox.tasks.final_reduce([success_result, failed_result], config)

        assert exit_code == 1

    def test_final_reduce_skipped_is_ok(self) -> None:
        config = mock.Mock()

        mock_session = mock.Mock()
        success_result = nox.sessions.Result(
            session=mock_session, status=Status.SUCCESS
        )
        skipped_result = nox.sessions.Result(
            session=mock_session, status=Status.SKIPPED
        )

        exit_code = nox.tasks.final_reduce([success_result, skipped_result], config)

        assert exit_code == 0

    def test_final_reduce_aborted_is_error(self) -> None:
        config = mock.Mock()

        mock_session = mock.Mock()
        success_result = nox.sessions.Result(
            session=mock_session, status=Status.SUCCESS
        )
        aborted_result = nox.sessions.Result(
            session=mock_session, status=Status.ABORTED
        )

        exit_code = nox.tasks.final_reduce([success_result, aborted_result], config)

        assert exit_code == 1

    def test_final_reduce_empty(self) -> None:
        config = mock.Mock()

        exit_code = nox.tasks.final_reduce([], config)

        assert exit_code == 0


class TestPrintSummary:
    def test_print_summary_one_result(self) -> None:
        results = [mock.sentinel.RESULT]
        with mock.patch("nox.tasks.logger", autospec=True) as logger:
            answer = nox.tasks.print_summary(results, mock.Mock())
            assert not logger.warning.called
            assert not logger.success.called
            assert not logger.error.called
        assert answer is results

    def test_print_summary_multiple_results(self) -> None:
        with mock.patch.object(Result, "log") as mock_log:
            results = [
                Result(
                    session=typing.cast(
                        "nox.sessions.SessionRunner",
                        mock.Mock(friendly_name="foo"),
                    ),
                    status=Status.SUCCESS,
                ),
                Result(
                    session=typing.cast(
                        "nox.sessions.SessionRunner",
                        mock.Mock(friendly_name="bar"),
                    ),
                    status=Status.FAILED,
                ),
            ]

            answer = nox.tasks.print_summary(results, mock.Mock())

            assert mock_log.call_count == 2
            calls = mock_log.call_args_list
            assert "foo: success" in calls[0][0][0]
            assert "bar: failed" in calls[1][0][0]

        assert answer is results


class TestCreateReport:
    def test_create_report_noop(self) -> None:
        config = _options.options.namespace(report=None)
        with mock.patch.object(__import__("builtins"), "open", autospec=True) as open_:
            results = nox.tasks.create_report(mock.sentinel.RESULTS, config)
            assert not open_.called
        assert results is mock.sentinel.RESULTS

    def test_create_report(self) -> None:
        config = _options.options.namespace(report="/path/to/report")
        results = [
            Result(
                session=typing.cast(
                    "nox.sessions.SessionRunner",
                    argparse.Namespace(signatures=["foosig"], name="foo", func=object()),
                ),
                status=Status.SUCCESS,
            )
        ]
        with mock.patch.object(__import__("builtins"), "open", autospec=True) as open_:
            with mock.patch.object(json, "dump", autospec=True) as dump:
                answer = nox.tasks.create_report(results, config)
                assert answer is results
                dump.assert_called_once_with(
                    {
                        "result": 1,
                        "sessions": [
                            {
                                "name": "foo",
                                "signatures": ["foosig"],
                                "result": "success",
                                "result_code": 1,
                                "args": {},
                                "duration": 0.0,
                            }
                        ],
                    },
                    mock.ANY,
                    indent=2,
                )
            open_.assert_called_once_with("/path/to/report", "w", encoding="utf-8")

    def test_create_report_with_failed_session(self, tmp_path: Path) -> None:
        report_path = tmp_path / "report.json"
        config = _options.options.namespace(report=str(report_path))

        mock_session_success = mock.Mock()
        mock_session_success.name = "success"
        mock_session_success.signatures = ["success"]
        mock_session_success.func.call_spec = {}

        mock_session_failed = mock.Mock()
        mock_session_failed.name = "failed"
        mock_session_failed.signatures = ["failed"]
        mock_session_failed.func.call_spec = {}

        results = [
            Result(
                session=mock_session_success,
                status=Status.SUCCESS,
                duration=1.0,
            ),
            Result(
                session=mock_session_failed,
                status=Status.FAILED,
                duration=0.5,
            ),
        ]

        nox.tasks.create_report(results, config)

        with open(report_path, encoding="utf-8") as f:
            report = json.load(f)

        assert report["result"] == 0
        assert len(report["sessions"]) == 2
        assert report["sessions"][0]["result_code"] == 1
        assert report["sessions"][1]["result_code"] == 0


class TestRunManifest:
    def test_run_manifest_all_success(self) -> None:
        config = _options.options.namespace(stop_on_first_error=False)
        sessions_ = [
            typing.cast("nox.sessions.SessionRunner", mock.Mock(spec=nox.sessions.SessionRunner)),
            typing.cast("nox.sessions.SessionRunner", mock.Mock(spec=nox.sessions.SessionRunner)),
        ]
        manifest = Manifest({}, config)
        manifest._queue = copy.copy(sessions_)

        for mock_session in sessions_:
            mock_session.execute.return_value = Result(
                session=mock_session, status=Status.SUCCESS
            )
            mock_session.func = session_func

        results = nox.tasks.run_manifest(manifest, global_config=config)

        assert len(results) == 2
        assert all(result.status == Status.SUCCESS for result in results)

    def test_run_manifest_abort_on_first_failure(self) -> None:
        config = _options.options.namespace(stop_on_first_error=True)
        sessions_ = [
            typing.cast("nox.sessions.SessionRunner", mock.Mock(spec=nox.sessions.SessionRunner)),
            typing.cast("nox.sessions.SessionRunner", mock.Mock(spec=nox.sessions.SessionRunner)),
        ]
        manifest = Manifest({}, config)
        manifest._queue = copy.copy(sessions_)

        for mock_session in sessions_:
            mock_session.execute.return_value = Result(
                session=mock_session, status=Status.FAILED
            )
            mock_session.func = session_func

        results = nox.tasks.run_manifest(manifest, global_config=config)

        assert len(results) == 1
        assert results[0].status == Status.FAILED
        assert sessions_[0].execute.called
        assert not sessions_[1].execute.called


class TestEndToEndExecutionChain:
    def test_full_execution_chain_with_mock_venv(
        self,
        tmp_path: Path,
    ) -> None:
        @nox.session(py=False)
        def test_session(session):
            session.run("echo", "hello")

        @nox.session(py=False)
        def lint_session(session):
            session.run("flake8")

        config = _options.options.namespace(
            noxfile="noxfile.py",
            sessions=("test_session", "lint_session"),
            pythons=None,
            keywords=None,
            tags=None,
            posargs=[],
            reuse_venv=None,
            stop_on_first_error=False,
            envdir=str(tmp_path / ".nox"),
            error_on_external_run=False,
            error_on_missing_interpreters=False,
            invoked_from=str(tmp_path),
            report=None,
            list_sessions=False,
        )

        manifest = Manifest(
            {"test_session": test_session, "lint_session": lint_session}, config
        )
        assert len(manifest) == 2

        with mock.patch("nox.sessions.get_virtualenv") as mock_get_venv:
            mock_venv = mock.MagicMock()
            mock_venv.env = {}
            mock_venv.bin_paths = ["/mock/bin"]
            mock_venv.bin = "/mock/bin/python"
            mock_venv.venv_backend = "virtualenv"

            def mock_get_env(self, env, *, include_outer_env=True):
                return {**env, "PATH": "/mock/bin"}

            mock_venv._get_env = mock_get_env.__get__(mock_venv)
            mock_get_venv.return_value = mock_venv

            with mock.patch("nox.command.run") as mock_run:
                mock_run.return_value = True

                results = nox.tasks.run_manifest(manifest, config)

                assert len(results) == 2
                assert all(r.status == Status.SUCCESS for r in results)

                summary_result = nox.tasks.print_summary(results, config)
                assert summary_result is results

                exit_code = nox.tasks.final_reduce(results, config)
                assert exit_code == 0

    def test_execution_chain_with_failed_session(
        self,
        tmp_path: Path,
    ) -> None:
        config = _options.options.namespace(stop_on_first_error=False)
        sessions_ = [
            typing.cast("nox.sessions.SessionRunner", mock.Mock(spec=nox.sessions.SessionRunner)),
            typing.cast("nox.sessions.SessionRunner", mock.Mock(spec=nox.sessions.SessionRunner)),
        ]
        manifest = Manifest({}, config)
        manifest._queue = copy.copy(sessions_)

        sessions_[0].execute.return_value = Result(
            session=sessions_[0], status=Status.SUCCESS
        )
        sessions_[1].execute.return_value = Result(
            session=sessions_[1], status=Status.FAILED
        )
        for s in sessions_:
            s.func = session_func

        results = nox.tasks.run_manifest(manifest, global_config=config)

        assert len(results) == 2
        assert results[0].status == Status.SUCCESS
        assert results[1].status == Status.FAILED

        exit_code = nox.tasks.final_reduce(results, config)
        assert exit_code == 1

    def test_execution_chain_stop_on_first_error(self) -> None:
        config = _options.options.namespace(stop_on_first_error=True)
        sessions_ = [
            typing.cast("nox.sessions.SessionRunner", mock.Mock(spec=nox.sessions.SessionRunner)),
            typing.cast("nox.sessions.SessionRunner", mock.Mock(spec=nox.sessions.SessionRunner)),
        ]
        manifest = Manifest({}, config)
        manifest._queue = copy.copy(sessions_)

        for mock_session in sessions_:
            mock_session.execute.return_value = Result(
                session=mock_session, status=Status.FAILED
            )
            mock_session.func = session_func

        results = nox.tasks.run_manifest(manifest, global_config=config)

        assert len(results) == 1
        assert results[0].status == Status.FAILED
        assert sessions_[0].execute.called
        assert not sessions_[1].execute.called
