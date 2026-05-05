# Copyright 2026 The Nox Authors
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
"""
Session execution chain integration tests.

This module tests the full session execution pipeline with scenarios that:
1. CLI/noxfile options 合并优先级 (CLI/noxfile options merge priority)
2. Manifest 参数化后过滤结果 (Manifest filter results after parametrization)
3. SessionRunner 对 virtualenv fallback 的选择 (SessionRunner virtualenv fallback selection)
4. Session.run 对外部命令和失败退出码的处理 (Session.run external command and exit code handling)
5. Result.serialize/report JSON 字段稳定性 (Result.serialize/report JSON field stability)
6. final_reduce 对 success/failed/skipped/aborted 的退出码判断 (final_reduce exit code determination)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from textwrap import dedent
from typing import TYPE_CHECKING, Any
from unittest import mock

import pytest

import nox
import nox._decorators
import nox._options
import nox.command
import nox.manifest
import nox.popen
import nox.sessions
import nox.tasks
import nox.virtualenv
from nox._decorators import Call, Func
from nox.logger import logger

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from pytest_mock import MockerFixture


@pytest.fixture(autouse=True)
def reset_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reset the registry between tests."""
    monkeypatch.setattr("nox.registry._REGISTRY", {})


@pytest.fixture
def reset_noxfile_options() -> Generator[None, None, None]:
    """Reset noxfile options between tests."""
    original_options = nox.options
    try:
        nox.options = nox._options.options.noxfile_namespace()
        yield
    finally:
        nox.options = original_options


def create_mock_sessions() -> dict[str, Any]:
    """Create mock session functions for testing."""
    sessions: dict[str, Any] = {}
    sessions["foo"] = mock.Mock(
        spec=(), python=None, venv_backend=None, tags=["baz"], default=True
    )
    sessions["bar"] = mock.Mock(
        spec=(),
        python=None,
        venv_backend=None,
        tags=["baz", "qux"],
        default=False,
    )
    return sessions


def create_mock_config() -> Any:
    """Create mock config for testing."""
    cfg = mock.sentinel.MOCKED_CONFIG
    cfg.force_venv_backend = None
    cfg.default_venv_backend = None
    cfg.extra_pythons = None
    cfg.force_pythons = None
    cfg.posargs = []
    cfg.stop_on_first_error = False
    return cfg


class FakeEnv(mock.MagicMock):
    """Mock environment for testing."""

    _get_env = nox.virtualenv.VirtualEnv._get_env


def make_fake_env(venv_backend: str = "venv", **kwargs: Any) -> FakeEnv:
    """Create a fake environment."""
    return FakeEnv(
        spec=nox.virtualenv.VirtualEnv,
        env={},
        venv_backend=venv_backend,
        **kwargs,
    )


def make_session_runner(
    name: str = "test",
    func: Callable[..., Any] | None = None,
    global_config: argparse.Namespace | None = None,
) -> nox.sessions.SessionRunner:
    """Create a SessionRunner for testing."""
    if func is None:

        def default_func(session: nox.sessions.Session) -> None:
            pass

        func = default_func

    if global_config is None:
        global_config = nox._options.options.namespace(
            posargs=[],
            error_on_external_run=False,
            install_only=False,
            invoked_from=os.getcwd(),
            envdir=".nox",
            noxfile=os.path.join(os.getcwd(), "noxfile.py"),
            reuse_venv="no",
            no_venv=False,
        )

    manifest = mock.create_autospec(nox.manifest.Manifest)

    if not isinstance(func, Func):
        func = Func(func, python=None)

    return nox.sessions.SessionRunner(
        name=name,
        signatures=[name],
        func=func,
        global_config=global_config,
        manifest=manifest,
    )


# =============================================================================
# 1. CLI/noxfile options 合并优先级测试
# =============================================================================


class TestOptionsMergePriority:
    """测试 CLI 选项和 noxfile 选项的合并优先级."""

    @pytest.mark.usefixtures("reset_noxfile_options")
    def test_reuse_venv_cli_overrides_noxfile(self, tmp_path: Path) -> None:
        """CLI --reuse-venv 应覆盖 noxfile 中的设置."""
        noxfile_content = dedent("""
            import nox
            nox.options.reuse_venv = "always"

            @nox.session
            def test(session):
                pass
        """)
        noxfile = tmp_path / "noxfile.py"
        noxfile.write_text(noxfile_content, encoding="utf-8")

        config = nox._options.options.namespace(
            noxfile=str(noxfile),
            posargs=[],
            reuse_venv="never",
            reuse_existing_virtualenvs=False,
            no_reuse_existing_virtualenvs=False,
        )

        module = nox.tasks.load_nox_module(config)
        assert not isinstance(module, int)

        nox.tasks.merge_noxfile_options(module, config)

        assert config.reuse_venv == "never"

    @pytest.mark.usefixtures("reset_noxfile_options")
    def test_sessions_cli_overrides_noxfile(self, tmp_path: Path) -> None:
        """CLI --sessions 应覆盖 noxfile 中的设置."""
        noxfile_content = dedent("""
            import nox
            nox.options.sessions = ["lint", "test"]

            @nox.session
            def lint(session):
                pass

            @nox.session
            def test(session):
                pass

            @nox.session
            def docs(session):
                pass
        """)
        noxfile = tmp_path / "noxfile.py"
        noxfile.write_text(noxfile_content, encoding="utf-8")

        config = nox._options.options.namespace(
            noxfile=str(noxfile),
            posargs=[],
            sessions=["docs"],
            keywords="",
            tags=None,
            pythons=(),
        )

        module = nox.tasks.load_nox_module(config)
        assert not isinstance(module, int)

        nox.tasks.merge_noxfile_options(module, config)

        assert config.sessions == ["docs"]

    @pytest.mark.usefixtures("reset_noxfile_options")
    def test_default_venv_backend_merge(self, tmp_path: Path) -> None:
        """测试 default_venv_backend 的合并逻辑: CLI > noxfile > default."""
        noxfile_content = dedent("""
            import nox
            nox.options.default_venv_backend = "uv"

            @nox.session
            def test(session):
                pass
        """)
        noxfile = tmp_path / "noxfile.py"
        noxfile.write_text(noxfile_content, encoding="utf-8")

        config_cli_override = nox._options.options.namespace(
            noxfile=str(noxfile),
            posargs=[],
            default_venv_backend="venv",
        )

        module = nox.tasks.load_nox_module(config_cli_override)
        assert not isinstance(module, int)
        nox.tasks.merge_noxfile_options(module, config_cli_override)
        assert config_cli_override.default_venv_backend == "venv"

        config_noxfile = nox._options.options.namespace(
            noxfile=str(noxfile),
            posargs=[],
            default_venv_backend=None,
        )
        nox.tasks.merge_noxfile_options(module, config_noxfile)
        assert config_noxfile.default_venv_backend == "uv"

    @pytest.mark.usefixtures("reset_noxfile_options")
    def test_force_venv_backend_override_all(self, tmp_path: Path) -> None:
        """--force-venv-backend 应覆盖所有其他设置."""
        noxfile_content = dedent("""
            import nox
            nox.options.default_venv_backend = "uv"
            nox.options.force_venv_backend = "virtualenv"

            @nox.session(venv_backend="conda")
            def test(session):
                pass
        """)
        noxfile = tmp_path / "noxfile.py"
        noxfile.write_text(noxfile_content, encoding="utf-8")

        config = nox._options.options.namespace(
            noxfile=str(noxfile),
            posargs=[],
            force_venv_backend="venv",
            default_venv_backend=None,
            no_venv=False,
        )

        module = nox.tasks.load_nox_module(config)
        assert not isinstance(module, int)
        nox.tasks.merge_noxfile_options(module, config)

        assert config.force_venv_backend == "venv"

    @pytest.mark.usefixtures("reset_noxfile_options")
    def test_envdir_merge(self, tmp_path: Path) -> None:
        """测试 envdir 的合并逻辑: CLI > noxfile > default."""
        noxfile_content = dedent("""
            import nox
            from pathlib import Path
            nox.options.envdir = "custom_nox_dir"

            @nox.session
            def test(session):
                pass
        """)
        noxfile = tmp_path / "noxfile.py"
        noxfile.write_text(noxfile_content, encoding="utf-8")

        config_cli = nox._options.options.namespace(
            noxfile=str(noxfile),
            posargs=[],
            envdir=Path("/tmp/cli_envdir"),
        )

        module = nox.tasks.load_nox_module(config_cli)
        assert not isinstance(module, int)
        nox.tasks.merge_noxfile_options(module, config_cli)
        assert str(config_cli.envdir).endswith("cli_envdir")


# =============================================================================
# 2. Manifest 参数化后过滤结果测试
# =============================================================================


class TestManifestParametrizedFilter:
    """测试 Manifest 参数化后的过滤逻辑."""

    def test_filter_by_name_parametrized_session(self) -> None:
        """测试按名称过滤参数化的会话."""
        manifest = nox.manifest.Manifest({}, create_mock_config())

        @nox.parametrize("param", ("a", "b", "c"))
        def my_session(session: nox.Session, param: str) -> None:
            pass

        func = Func(my_session, python=None)

        for session in manifest.make_session("my_session", func):
            manifest.add_session(session)

        assert len(manifest._all_sessions) == 3
        assert len(manifest) == 3

        manifest.filter_by_name(["my_session(param='a')"])
        assert len(manifest) == 1
        session = next(manifest)
        assert session.func.call_spec == {"param": "a"}

    def test_filter_by_python_interpreter(self) -> None:
        """测试按 Python 版本过滤会话."""
        sessions = create_mock_sessions()
        manifest = nox.manifest.Manifest(sessions, create_mock_config())

        manifest["foo"].func.python = "3.8"
        manifest["bar"].func.python = "3.7"

        manifest.filter_by_python_interpreter(("3.8",))

        assert "foo" in manifest
        assert "bar" not in manifest

    def test_filter_by_keywords_with_tags(self) -> None:
        """测试使用关键字和标签过滤."""
        sessions = create_mock_sessions()
        manifest = nox.manifest.Manifest(sessions, create_mock_config())

        assert len(manifest) == 2
        manifest.filter_by_keywords("foo or bar")
        assert len(manifest) == 2
        manifest.filter_by_keywords("foo")
        assert len(manifest) == 1
        manifest.filter_by_keywords("not baz")
        assert len(manifest) == 0

    @pytest.mark.parametrize(
        ("tags", "session_count"),
        [
            (["baz", "qux"], 2),
            (["baz"], 2),
            (["qux"], 1),
            (["missing"], 0),
            (["baz", "missing"], 2),
        ],
    )
    def test_filter_by_tags(self, tags: list[str], session_count: int) -> None:
        """测试按标签过滤（OR 关系）."""
        sessions = create_mock_sessions()
        manifest = nox.manifest.Manifest(sessions, create_mock_config())

        assert len(manifest) == 2
        manifest.filter_by_tags(tags)
        assert len(manifest) == session_count

    def test_filter_by_default_flag(self) -> None:
        """测试按 default 标志过滤."""
        sessions = create_mock_sessions()
        manifest = nox.manifest.Manifest(sessions, create_mock_config())

        assert len(manifest) == 2
        manifest.filter_by_default()

        assert len(manifest) == 1
        assert next(manifest).name == "foo"

    def test_parametrized_sessions_multiple_pythons(self) -> None:
        """测试参数化会话的多 Python 版本."""
        manifest = nox.manifest.Manifest({}, create_mock_config())

        @nox.parametrize("param", ("a", "b"))
        def my_session(session: nox.Session, param: str) -> None:
            pass

        func = Func(my_session, python=["2.7", "3.6"])

        for session in manifest.make_session("my_session", func):
            manifest.add_session(session)

        assert len(manifest) == 4


# =============================================================================
# 3. SessionRunner 对 virtualenv fallback 的选择测试
# =============================================================================


class TestSessionRunnerVenvFallback:
    """测试 SessionRunner 对 virtualenv fallback 的选择逻辑."""

    def test_get_virtualenv_fallback_chain(self, tmp_path: Path) -> None:
        """测试虚拟环境后端的 fallback 链."""
        with mock.patch.object(
            nox.virtualenv,
            "OPTIONAL_VENVS",
            {"conda": False, "mamba": False, "micromamba": False, "uv": False},
        ):
            venv = nox.virtualenv.get_virtualenv(
                "conda",
                "uv",
                "venv",
                download_python="auto",
                envdir=str(tmp_path),
                reuse_existing=False,
            )

            assert isinstance(venv, nox.virtualenv.VirtualEnv)
            assert venv.venv_backend == "venv"

    def test_get_virtualenv_no_available_backends(self, tmp_path: Path) -> None:
        """测试没有可用后端时的错误."""
        with mock.patch.object(
            nox.virtualenv,
            "OPTIONAL_VENVS",
            {"conda": False, "mamba": False, "micromamba": False, "uv": False},
        ):
            with pytest.raises(ValueError, match="No backends present"):
                nox.virtualenv.get_virtualenv(
                    "conda",
                    "mamba",
                    download_python="auto",
                    envdir=str(tmp_path),
                    reuse_existing=False,
                )

    def test_get_virtualenv_non_optional_fallback(self, tmp_path: Path) -> None:
        """测试非可选后端不能有 fallback."""
        with pytest.raises(ValueError, match="Only optional backends"):
            nox.virtualenv.get_virtualenv(
                "venv",
                "virtualenv",
                download_python="auto",
                envdir=str(tmp_path),
                reuse_existing=False,
            )

    def test_sessionrunner_creates_venv_with_fallback(self) -> None:
        """测试 SessionRunner 使用 fallback 创建虚拟环境."""
        runner = make_session_runner()
        runner.func.venv_backend = "conda|uv|venv"

        with mock.patch.object(
            nox.virtualenv,
            "OPTIONAL_VENVS",
            {"conda": False, "mamba": False, "micromamba": False, "uv": False},
        ):
            with mock.patch(
                "nox.virtualenv.VirtualEnv.create", return_value=True
            ) as mock_create:
                runner._create_venv()

                assert runner.venv is not None
                assert runner.venv.venv_backend == "venv"
                mock_create.assert_called_once()

    def test_sessionrunner_reuse_venv_decision_matrix(self) -> None:
        """测试 SessionRunner reuse_venv 决策矩阵."""
        test_cases = [
            ("always", None, True),
            ("always", False, True),
            ("always", True, True),
            ("never", None, False),
            ("never", False, False),
            ("never", True, False),
            ("yes", None, True),
            ("yes", False, False),
            ("yes", True, True),
            ("no", None, False),
            ("no", False, False),
            ("no", True, True),
        ]

        for global_reuse, func_reuse, expected in test_cases:
            runner = make_session_runner()
            runner.global_config.reuse_venv = global_reuse
            runner.func.reuse_venv = func_reuse

            result = runner.reuse_existing_venv()
            assert result == expected, (
                f"global={global_reuse}, func={func_reuse}, "
                f"expected {expected}, got {result}"
            )

    def test_sessionrunner_reuse_venv_invalid_value(self) -> None:
        """测试无效的 reuse_venv 值."""
        runner = make_session_runner()
        runner.global_config.reuse_venv = True

        with pytest.raises(
            AttributeError, match="reuse_venv must be set to"
        ):
            runner.reuse_existing_venv()


# =============================================================================
# 4. Session.run 对外部命令和失败退出码的处理测试
# =============================================================================


class TestSessionRunExternalCommand:
    """测试 Session.run 对外部命令和失败退出码的处理."""

    def test_run_success_code_default(self) -> None:
        """测试默认成功退出码 (0)."""
        session, runner = self._make_session_with_mock_venv()
        runner.venv = make_fake_env(bin_paths=["/test/bin"])

        with mock.patch.object(nox.command, "run", return_value=True) as mock_run:
            result = session.run("test", "arg1", "arg2")

            assert result is True
            mock_run.assert_called_once()

    def test_run_custom_success_codes(self) -> None:
        """测试自定义成功退出码."""
        session, runner = self._make_session_with_mock_venv()
        runner.venv = make_fake_env(bin_paths=["/test/bin"])

        with mock.patch.object(nox.command, "run", return_value=True) as mock_run:
            result = session.run("test", success_codes=[0, 5])

            assert result is True
            mock_run.assert_called_once()
            assert mock_run.call_args[1]["success_codes"] == [0, 5]

    def test_run_failed_command_raises(self) -> None:
        """测试命令失败时抛出异常."""
        session, runner = self._make_session_with_mock_venv()
        runner.venv = make_fake_env(bin_paths=["/test/bin"])

        with mock.patch.object(
            nox.command, "run", side_effect=nox.command.CommandFailed()
        ):
            with pytest.raises(nox.command.CommandFailed):
                session.run("failing_command")

    def test_run_explicit_external_allowed(self) -> None:
        """测试显式允许外部命令."""
        session, runner = self._make_session_with_mock_venv()
        runner.venv = make_fake_env(bin_paths=["/test/bin"])
        runner.venv.is_sandboxed = True

        with mock.patch.object(nox.command, "run", return_value="output") as mock_run:
            result = session.run("external_cmd", external=True, silent=True)

            assert result == "output"
            mock_run.assert_called_once()
            assert mock_run.call_args[1]["external"] is True

    def test_run_passthrough_env_allows_external(self) -> None:
        """测试 PassthroughEnv 始终允许外部命令."""
        session, runner = self._make_session_with_mock_venv()
        runner.venv = nox.virtualenv.PassthroughEnv()

        with mock.patch.object(nox.command, "run", return_value=True) as mock_run:
            session.run("external_cmd")

            mock_run.assert_called_once()
            assert mock_run.call_args[1]["external"] is True

    def test_run_install_only_skips_run(self, caplog: pytest.LogCaptureFixture) -> None:
        """测试 --install-only 时跳过普通 run 调用."""
        session, runner = self._make_session_with_mock_venv()
        runner.global_config.install_only = True
        runner.venv = make_fake_env(bin_paths=["/test/bin"])

        with mock.patch.object(nox.command, "run") as mock_run:
            result = session.run("test_command")

            assert result is None
            mock_run.assert_not_called()
            assert "install-only" in caplog.text

    def test_run_install_not_skipped_in_install_only(self) -> None:
        """测试 --install-only 时不跳过 run_install."""
        session, runner = self._make_session_with_mock_venv()
        runner.global_config.install_only = True
        runner.venv = make_fake_env(bin_paths=["/test/bin"])

        with mock.patch.object(nox.command, "run", return_value=True) as mock_run:
            result = session.run_install("test_command")

            assert result is True
            mock_run.assert_called_once()

    def _make_session_with_mock_venv(
        self,
    ) -> tuple[nox.sessions.Session, nox.sessions.SessionRunner]:
        """创建带有 mock 虚拟环境的 session."""
        func = mock.Mock(spec=["python"], python="3.7")
        runner = nox.sessions.SessionRunner(
            name="test",
            signatures=["test"],
            func=func,
            global_config=nox._options.options.namespace(
                posargs=[],
                error_on_external_run=False,
                install_only=False,
                invoked_from=os.getcwd(),
            ),
            manifest=mock.create_autospec(nox.manifest.Manifest),
        )
        runner.venv = make_fake_env(bin_paths=["/no/bin/for/you"])
        return nox.sessions.Session(runner=runner), runner


# =============================================================================
# 5. Result.serialize/report JSON 字段稳定性测试
# =============================================================================


class TestResultSerialize:
    """测试 Result.serialize 和 report JSON 字段稳定性."""

    def test_result_serialize_fields(self) -> None:
        """测试序列化字段的稳定性."""
        mock_session = mock.MagicMock()
        mock_session.signatures = ["test(param='value')"]
        mock_session.name = "test"
        mock_session.func = mock.MagicMock()
        mock_session.func.call_spec = {"param": "value"}

        result = nox.sessions.Result(
            session=mock_session,
            status=nox.sessions.Status.SUCCESS,
            duration=1.5,
        )

        serialized = result.serialize()

        assert set(serialized.keys()) == {
            "args",
            "name",
            "result",
            "result_code",
            "signatures",
            "duration",
        }

        assert serialized["name"] == "test"
        assert serialized["result"] == "success"
        assert serialized["result_code"] == 1
        assert serialized["signatures"] == ["test(param='value')"]
        assert serialized["args"] == {"param": "value"}
        assert serialized["duration"] == 1.5

    def test_result_serialize_all_statuses(self) -> None:
        """测试所有状态的序列化."""
        mock_session = mock.MagicMock()
        mock_session.signatures = ["test"]
        mock_session.name = "test"
        mock_session.func.call_spec = {}

        test_cases = [
            (nox.sessions.Status.SUCCESS, "success", 1),
            (nox.sessions.Status.SKIPPED, "skipped", 2),
            (nox.sessions.Status.FAILED, "failed", 0),
            (nox.sessions.Status.ABORTED, "aborted", -1),
        ]

        for status, expected_result, expected_code in test_cases:
            result = nox.sessions.Result(
                session=mock_session,
                status=status,
                duration=0.0,
            )
            serialized = result.serialize()
            assert serialized["result"] == expected_result
            assert serialized["result_code"] == expected_code

    def test_create_report_json_structure(self, tmp_path: Path) -> None:
        """测试 create_report 生成的 JSON 结构."""
        report_path = str(tmp_path / "report.json")

        mock_session1 = mock.MagicMock()
        mock_session1.signatures = ["test1"]
        mock_session1.name = "test1"
        mock_session1.func.call_spec = {}

        mock_session2 = mock.MagicMock()
        mock_session2.signatures = ["test2"]
        mock_session2.name = "test2"
        mock_session2.func.call_spec = {}

        results = [
            nox.sessions.Result(
                session=mock_session1, status=nox.sessions.Status.SUCCESS, duration=1.0
            ),
            nox.sessions.Result(
                session=mock_session2, status=nox.sessions.Status.FAILED, duration=2.5
            ),
        ]

        config = nox._options.options.namespace(report=report_path)

        nox.tasks.create_report(results, config)

        with open(report_path, encoding="utf-8") as f:
            report = json.load(f)

        assert "result" in report
        assert "sessions" in report
        assert len(report["sessions"]) == 2
        assert report["result"] == 0

        session1 = report["sessions"][0]
        assert session1["result"] == "success"
        assert session1["result_code"] == 1

        session2 = report["sessions"][1]
        assert session2["result"] == "failed"
        assert session2["result_code"] == 0

    def test_result_imperfect_messages(self) -> None:
        """测试 result.imperfect 消息格式."""
        mock_session = mock.MagicMock()
        mock_session.signatures = ["test"]
        mock_session.name = "test"
        mock_session.func.call_spec = {}

        success_result = nox.sessions.Result(
            session=mock_session,
            status=nox.sessions.Status.SUCCESS,
            duration=0.0,
        )
        assert "was successful" in success_result.imperfect

        failed_result = nox.sessions.Result(
            session=mock_session,
            status=nox.sessions.Status.FAILED,
            reason="something went wrong",
            duration=0.0,
        )
        assert "failed: something went wrong" in failed_result.imperfect

        skipped_result = nox.sessions.Result(
            session=mock_session,
            status=nox.sessions.Status.SKIPPED,
            reason="optional reason",
            duration=0.0,
        )
        assert "skipped: optional reason" in skipped_result.imperfect

        aborted_result = nox.sessions.Result(
            session=mock_session,
            status=nox.sessions.Status.ABORTED,
            reason="user aborted",
            duration=0.0,
        )
        assert "aborted: user aborted" in aborted_result.imperfect


# =============================================================================
# 6. final_reduce 对 success/failed/skipped/aborted 的退出码判断测试
# =============================================================================


class TestFinalReduce:
    """测试 final_reduce 对各种状态的退出码判断."""

    def _make_result(
        self, status: nox.sessions.Status
    ) -> nox.sessions.Result:
        """创建指定状态的 Result 对象."""
        mock_session = mock.MagicMock()
        mock_session.signatures = ["test"]
        mock_session.name = "test"
        mock_session.func.call_spec = {}
        return nox.sessions.Result(
            session=mock_session,
            status=status,
            duration=0.0,
        )

    def test_final_reduce_all_success(self) -> None:
        """测试所有成功时返回 0."""
        results = [
            self._make_result(nox.sessions.Status.SUCCESS),
            self._make_result(nox.sessions.Status.SUCCESS),
            self._make_result(nox.sessions.Status.SKIPPED),
        ]

        config = argparse.Namespace()
        exit_code = nox.tasks.final_reduce(results, config)

        assert exit_code == 0

    def test_final_reduce_with_failure(self) -> None:
        """测试有失败时返回 1."""
        results = [
            self._make_result(nox.sessions.Status.SUCCESS),
            self._make_result(nox.sessions.Status.FAILED),
            self._make_result(nox.sessions.Status.SKIPPED),
        ]

        config = argparse.Namespace()
        exit_code = nox.tasks.final_reduce(results, config)

        assert exit_code == 1

    def test_final_reduce_with_aborted(self) -> None:
        """测试有中止时返回 1."""
        results = [
            self._make_result(nox.sessions.Status.SUCCESS),
            self._make_result(nox.sessions.Status.ABORTED),
        ]

        config = argparse.Namespace()
        exit_code = nox.tasks.final_reduce(results, config)

        assert exit_code == 1

    def test_final_reduce_skipped_only(self) -> None:
        """测试只有跳过的会话时返回 0."""
        results = [
            self._make_result(nox.sessions.Status.SKIPPED),
            self._make_result(nox.sessions.Status.SKIPPED),
        ]

        config = argparse.Namespace()
        exit_code = nox.tasks.final_reduce(results, config)

        assert exit_code == 0

    def test_final_reduce_empty_results(self) -> None:
        """测试空结果列表返回 0."""
        results: list[nox.sessions.Result] = []

        config = argparse.Namespace()
        exit_code = nox.tasks.final_reduce(results, config)

        assert exit_code == 0

    def test_result_bool_value(self) -> None:
        """测试 Result 的布尔值."""
        assert bool(self._make_result(nox.sessions.Status.SUCCESS)) is True
        assert bool(self._make_result(nox.sessions.Status.SKIPPED)) is True
        assert bool(self._make_result(nox.sessions.Status.FAILED)) is False
        assert bool(self._make_result(nox.sessions.Status.ABORTED)) is False

    def test_all_results_truthy(self) -> None:
        """测试 all() 对 Result 列表的行为."""
        success_results = [
            self._make_result(nox.sessions.Status.SUCCESS),
            self._make_result(nox.sessions.Status.SKIPPED),
        ]
        assert all(success_results) is True

        failure_results = [
            self._make_result(nox.sessions.Status.SUCCESS),
            self._make_result(nox.sessions.Status.FAILED),
        ]
        assert all(failure_results) is False

        aborted_results = [
            self._make_result(nox.sessions.Status.SUCCESS),
            self._make_result(nox.sessions.Status.ABORTED),
        ]
        assert all(aborted_results) is False


# =============================================================================
# 集成测试：完整执行链路
# =============================================================================


class TestFullExecutionChain:
    """测试完整的 session 执行链路."""

    def test_session_runner_execute_success(self) -> None:
        """测试 SessionRunner 成功执行."""
        runner = make_session_runner()

        executed = []

        def test_func(session: nox.sessions.Session) -> None:
            executed.append(True)

        runner.func = Func(test_func)
        runner._create_venv = mock.Mock()
        runner.venv = make_fake_env(bin_paths=["/test/bin"])

        result = runner.execute()

        assert len(executed) == 1
        assert result.status == nox.sessions.Status.SUCCESS
        assert bool(result) is True

    def test_session_runner_execute_skip(self) -> None:
        """测试 SessionRunner 跳过会话."""
        runner = make_session_runner()

        def test_func(session: nox.sessions.Session) -> None:
            session.skip("test skip reason")

        runner.func = Func(test_func)
        runner._create_venv = mock.Mock()
        runner.venv = make_fake_env(bin_paths=["/test/bin"])

        result = runner.execute()

        assert result.status == nox.sessions.Status.SKIPPED
        assert result.reason == "test skip reason"
        assert bool(result) is True

    def test_session_runner_execute_abort(self) -> None:
        """测试 SessionRunner 中止会话."""
        runner = make_session_runner()

        def test_func(session: nox.sessions.Session) -> None:
            session.error("test abort reason")

        runner.func = Func(test_func)
        runner._create_venv = mock.Mock()
        runner.venv = make_fake_env(bin_paths=["/test/bin"])

        result = runner.execute()

        assert result.status == nox.sessions.Status.ABORTED
        assert result.reason == "test abort reason"
        assert bool(result) is False

    def test_session_runner_execute_command_failed(self) -> None:
        """测试 SessionRunner 命令执行失败."""
        runner = make_session_runner()

        def test_func(session: nox.sessions.Session) -> None:
            raise nox.command.CommandFailed()

        runner.func = Func(test_func)
        runner._create_venv = mock.Mock()
        runner.venv = make_fake_env(bin_paths=["/test/bin"])

        result = runner.execute()

        assert result.status == nox.sessions.Status.FAILED
        assert bool(result) is False

    def test_session_runner_execute_exception(self) -> None:
        """测试 SessionRunner 执行中抛出异常."""
        runner = make_session_runner()

        def test_func(session: nox.sessions.Session) -> None:
            msg = "unexpected error"
            raise ValueError(msg)

        runner.func = Func(test_func)
        runner._create_venv = mock.Mock()
        runner.venv = make_fake_env(bin_paths=["/test/bin"])

        result = runner.execute()

        assert result.status == nox.sessions.Status.FAILED
        assert bool(result) is False

    def _make_result(
        self, status: nox.sessions.Status
    ) -> nox.sessions.Result:
        mock_session = mock.MagicMock()
        mock_session.signatures = ["test"]
        mock_session.name = "test"
        mock_session.func.call_spec = {}
        mock_session.func.should_warn = {}
        return nox.sessions.Result(
            session=mock_session,
            status=status,
            duration=0.0,
        )

    def test_run_manifest_stop_on_first_error(self) -> None:
        """测试 --stop-on-first-error 行为."""
        config = create_mock_config()
        config.stop_on_first_error = True

        mock_session1 = mock.MagicMock(spec=nox.sessions.SessionRunner)
        mock_session2 = mock.MagicMock(spec=nox.sessions.SessionRunner)

        mock_session1.execute.return_value = self._make_result(
            nox.sessions.Status.FAILED
        )
        mock_session1.func = mock.MagicMock()
        mock_session1.func.should_warn = {}

        mock_session2.execute.return_value = self._make_result(
            nox.sessions.Status.SUCCESS
        )
        mock_session2.func = mock.MagicMock()
        mock_session2.func.should_warn = {}

        manifest = nox.manifest.Manifest({}, config)
        manifest._queue = [mock_session1, mock_session2]

        results = nox.tasks.run_manifest(manifest, config)

        assert len(results) == 1
        assert mock_session1.execute.called
        assert not mock_session2.execute.called

    def test_run_manifest_continue_on_error(self) -> None:
        """测试没有 --stop-on-first-error 时继续执行."""
        config = create_mock_config()
        config.stop_on_first_error = False

        mock_session1 = mock.MagicMock(spec=nox.sessions.SessionRunner)
        mock_session2 = mock.MagicMock(spec=nox.sessions.SessionRunner)

        mock_session1.execute.return_value = self._make_result(
            nox.sessions.Status.FAILED
        )
        mock_session1.func = mock.MagicMock()
        mock_session1.func.should_warn = {}

        mock_session2.execute.return_value = self._make_result(
            nox.sessions.Status.SUCCESS
        )
        mock_session2.func = mock.MagicMock()
        mock_session2.func.should_warn = {}

        manifest = nox.manifest.Manifest({}, config)
        manifest._queue = [mock_session1, mock_session2]

        results = nox.tasks.run_manifest(manifest, config)

        assert len(results) == 2
        assert mock_session1.execute.called
        assert mock_session2.execute.called


# =============================================================================
# 使用临时 Noxfile 的真实场景集成测试
# =============================================================================


class TestNoxfileIntegration:
    """使用临时 noxfile 的真实场景测试."""

    @pytest.fixture(autouse=True)
    def reset_nox_options(self) -> Generator[None, None, None]:
        """重置 nox.options 全局变量."""
        original_options = nox.options
        nox.options = nox._options.options.noxfile_namespace()
        try:
            yield
        finally:
            nox.options = original_options

    def test_options_merge_using_generate_noxfile_options(
        self, generate_noxfile_options: Callable[..., str]
    ) -> None:
        """使用 generate_noxfile_options fixture 测试 options 合并."""
        noxfile_path = generate_noxfile_options(
            reuse_existing_virtualenvs=True,
        )

        config = nox._options.options.namespace(
            noxfile=noxfile_path,
            posargs=[],
            reuse_venv=None,
            reuse_existing_virtualenvs=False,
            no_reuse_existing_virtualenvs=False,
        )

        module = nox.tasks.load_nox_module(config)
        assert not isinstance(module, int)

        nox.tasks.merge_noxfile_options(module, config)

        assert config.reuse_venv == "yes"

    def test_options_merge_cli_overrides_noxfile(
        self, generate_noxfile_options: Callable[..., str]
    ) -> None:
        """CLI 选项应覆盖 noxfile 中的设置."""
        noxfile_path = generate_noxfile_options(
            reuse_venv="always",
        )

        config = nox._options.options.namespace(
            noxfile=noxfile_path,
            posargs=[],
            reuse_venv="never",
            reuse_existing_virtualenvs=False,
            no_reuse_existing_virtualenvs=False,
        )

        module = nox.tasks.load_nox_module(config)
        assert not isinstance(module, int)

        nox.tasks.merge_noxfile_options(module, config)

        assert config.reuse_venv == "never"

    def test_load_real_parametrized_noxfile(self) -> None:
        """加载真实的参数化 noxfile."""
        resources_path = os.path.join(os.path.dirname(__file__), "resources")
        noxfile_path = os.path.join(resources_path, "noxfile_parametrize.py")

        config = nox._options.options.namespace(
            noxfile=noxfile_path,
            posargs=[],
            sessions=None,
            pythons=(),
            keywords="",
        )

        module = nox.tasks.load_nox_module(config)
        assert not isinstance(module, int)

        manifest = nox.tasks.discover_manifest(module, config)
        assert manifest is not None

        assert len(manifest._all_sessions) == 2

        signatures = [s.signatures[0] for s in manifest._all_sessions]
        assert any("8.1.0" in s for s in signatures)
        assert any("7.5.0" in s for s in signatures)

    def test_filter_real_parametrized_noxfile(self) -> None:
        """过滤真实的参数化 noxfile 会话."""
        resources_path = os.path.join(os.path.dirname(__file__), "resources")
        noxfile_path = os.path.join(resources_path, "noxfile_parametrize.py")

        config = nox._options.options.namespace(
            noxfile=noxfile_path,
            posargs=[],
            sessions=None,
            pythons=(),
            keywords="",
        )

        module = nox.tasks.load_nox_module(config)
        assert not isinstance(module, int)

        manifest = nox.tasks.discover_manifest(module, config)
        assert manifest is not None

        assert len(manifest) == 2

        config_with_filter = nox._options.options.namespace(
            noxfile=noxfile_path,
            posargs=[],
            sessions=["check_package_files(8.1.0)"],
            pythons=(),
            keywords="",
        )
        manifest = nox.tasks.discover_manifest(module, config_with_filter)
        result = nox.tasks.filter_manifest(manifest, config_with_filter)

        assert result is manifest
        assert len(manifest) == 1

    def test_report_json_backwards_compatability(self, tmp_path: Path) -> None:
        """测试 report JSON 旧字段兼容性."""
        report_path = str(tmp_path / "report.json")

        mock_session1 = mock.MagicMock()
        mock_session1.signatures = ["test_session"]
        mock_session1.name = "test_session"
        mock_session1.func = mock.MagicMock()
        mock_session1.func.call_spec = {"foo": "bar"}

        results = [
            nox.sessions.Result(
                session=mock_session1,
                status=nox.sessions.Status.SUCCESS,
                duration=0.5,
            ),
        ]

        config = nox._options.options.namespace(report=report_path)

        nox.tasks.create_report(results, config)

        with open(report_path, encoding="utf-8") as f:
            report = json.load(f)

        assert "result" in report
        assert "sessions" in report
        assert len(report["sessions"]) == 1

        session_report = report["sessions"][0]
        required_fields = ["name", "signatures", "result", "result_code", "args", "duration"]
        for field in required_fields:
            assert field in session_report, f"Missing field: {field}"

        assert session_report["name"] == "test_session"
        assert session_report["result"] == "success"
        assert session_report["result_code"] == 1
        assert session_report["args"] == {"foo": "bar"}
        assert session_report["duration"] == 0.5

    def test_full_workflow_with_tmp_noxfile(self, tmp_path: Path) -> None:
        """测试完整 workflow 使用临时 noxfile."""
        noxfile_content = dedent("""
            import nox

            nox.options.sessions = ["session_a", "session_b"]
            nox.options.reuse_venv = "always"

            @nox.session(py=False, tags=["unit"])
            def session_a(session):
                pass

            @nox.session(py=False, tags=["integration"])
            def session_b(session):
                pass

            @nox.session(py=False, tags=["unit"], default=False)
            def session_c(session):
                pass
        """)
        noxfile = tmp_path / "noxfile.py"
        noxfile.write_text(noxfile_content, encoding="utf-8")

        config = nox._options.options.namespace(
            noxfile=str(noxfile),
            posargs=[],
            sessions=None,
            pythons=(),
            keywords="",
            tags=None,
        )

        module = nox.tasks.load_nox_module(config)
        assert not isinstance(module, int)

        nox.tasks.merge_noxfile_options(module, config)

        assert config.reuse_venv == "always"
        assert config.sessions == ["session_a", "session_b"]

        manifest = nox.tasks.discover_manifest(module, config)

        config_with_filter = nox._options.options.namespace(
            noxfile=str(noxfile),
            posargs=[],
            sessions=None,
            pythons=(),
            keywords="",
            tags=["unit"],
        )

        filtered_manifest = nox.tasks.discover_manifest(module, config_with_filter)
        result = nox.tasks.filter_manifest(filtered_manifest, config_with_filter)

        assert result is filtered_manifest
        assert len(filtered_manifest) == 2

    def test_status_enum_values_match_serialize(self) -> None:
        """验证 Status 枚举值与序列化结果一致."""
        test_cases = [
            (nox.sessions.Status.SUCCESS, "success", 1),
            (nox.sessions.Status.SKIPPED, "skipped", 2),
            (nox.sessions.Status.FAILED, "failed", 0),
            (nox.sessions.Status.ABORTED, "aborted", -1),
        ]

        for status, expected_str, expected_code in test_cases:
            mock_session = mock.MagicMock()
            mock_session.signatures = ["test"]
            mock_session.name = "test"
            mock_session.func.call_spec = {}

            result = nox.sessions.Result(
                session=mock_session,
                status=status,
                duration=0.0,
            )

            serialized = result.serialize()
            assert serialized["result"] == expected_str
            assert serialized["result_code"] == expected_code

            assert bool(result) == (status in (nox.sessions.Status.SUCCESS, nox.sessions.Status.SKIPPED))

    def test_list_sessions_json_output(self, capsys: pytest.CaptureFixture[str]) -> None:
        """测试 --list-sessions --json 输出格式."""
        mock_session = mock.MagicMock()
        mock_session.name = "foo"
        mock_session.friendly_name = "my_foo"
        mock_session.description = "A test session"
        mock_session.func = mock.MagicMock(python="3.10")
        mock_session.tags = ["unit", "test"]
        mock_session.func.call_spec = {}

        config = nox._options.options.namespace(
            list_sessions=True,
            noxfile="noxfile.py",
            json=True,
            color=False,
        )

        manifest = mock.create_autospec(nox.manifest.Manifest)
        manifest.list_all_sessions.return_value = [
            (mock_session, True),
        ]

        return_value = nox.tasks.honor_list_request(manifest, global_config=config)

        assert return_value == 0

        out = capsys.readouterr().out
        json_output = json.loads(out)

        assert len(json_output) == 1
        session_info = json_output[0]

        assert "session" in session_info
        assert "name" in session_info
        assert "description" in session_info
        assert "python" in session_info
        assert "tags" in session_info
        assert "call_spec" in session_info


# =============================================================================
# 完整 Workflow 集成测试
# =============================================================================


class TestFullWorkflowIntegration:
    """完整 workflow 集成测试，覆盖从 load_nox_module 到 final_reduce 的完整链路."""

    @pytest.fixture(autouse=True)
    def reset_nox_options(self) -> Generator[None, None, None]:
        """重置 nox.options 全局变量."""
        original_options = nox.options
        nox.options = nox._options.options.noxfile_namespace()
        try:
            yield
        finally:
            nox.options = original_options

    def _create_temp_noxfile(self, tmp_path: Path) -> Path:
        """创建带有多个 session 的临时 noxfile."""
        noxfile_content = dedent("""
            import nox

            nox.options.sessions = ["session_a", "session_b"]
            nox.options.reuse_venv = "yes"
            nox.options.envdir = "custom_envdir"

            @nox.session(py=False, tags=["unit", "fast"])
            def session_a(session):
                pass

            @nox.session(py=False, tags=["integration", "slow"])
            def session_b(session):
                pass

            @nox.session(py=False, tags=["unit"], default=False)
            def session_c(session):
                pass
        """)
        noxfile = tmp_path / "noxfile.py"
        noxfile.write_text(noxfile_content, encoding="utf-8")
        return noxfile

    def test_full_workflow_success_scenario(
        self, tmp_path: Path
    ) -> None:
        """测试完整成功场景：load → merge → discover → filter → run → report → reduce.

        覆盖：
        - load_nox_module: 加载临时 noxfile
        - merge_noxfile_options: 合并选项优先级
        - discover_manifest: 发现所有 sessions
        - filter_manifest: 按标签过滤
        - run_manifest: 执行会话（使用 mock）
        - create_report: 生成 JSON 报告
        - final_reduce: 计算最终退出码
        """
        noxfile = self._create_temp_noxfile(tmp_path)
        report_path = str(tmp_path / "report.json")

        config = nox._options.options.namespace(
            noxfile=str(noxfile),
            posargs=[],
            sessions=None,
            pythons=(),
            keywords="",
            tags=None,
            stop_on_first_error=False,
            report=report_path,
        )

        module = nox.tasks.load_nox_module(config)
        assert not isinstance(module, int)

        nox.tasks.merge_noxfile_options(module, config)

        assert config.reuse_venv == "yes"
        assert config.sessions == ["session_a", "session_b"]
        assert str(config.envdir).endswith("custom_envdir")

        manifest = nox.tasks.discover_manifest(module, config)
        assert len(manifest._all_sessions) == 3

        config_with_tags = nox._options.options.namespace(
            noxfile=str(noxfile),
            posargs=[],
            sessions=None,
            pythons=(),
            keywords="",
            tags=["unit"],
            stop_on_first_error=False,
            report=report_path,
        )

        filtered_manifest = nox.tasks.discover_manifest(module, config_with_tags)
        result = nox.tasks.filter_manifest(filtered_manifest, config_with_tags)

        assert result is filtered_manifest
        assert len(filtered_manifest) == 2

        original_queue = list(filtered_manifest)

        mock_sessions = []
        for idx, session_runner in enumerate(original_queue):
            mock_session_runner = mock.MagicMock(spec=nox.sessions.SessionRunner)
            mock_result = nox.sessions.Result(
                session=mock_session_runner,
                status=nox.sessions.Status.SUCCESS,
                duration=0.1 + idx * 0.2,
            )
            mock_session_runner.execute.return_value = mock_result
            mock_session_runner.name = session_runner.name
            mock_session_runner.signatures = session_runner.signatures
            mock_session_runner.func = mock.MagicMock()
            mock_session_runner.func.call_spec = {}
            mock_session_runner.func.should_warn = {}
            mock_sessions.append(mock_session_runner)

        filtered_manifest._queue = mock_sessions

        results = nox.tasks.run_manifest(filtered_manifest, config_with_tags)

        assert len(results) == 2
        for r in results:
            assert r.status == nox.sessions.Status.SUCCESS

        nox.tasks.create_report(results, config_with_tags)

        with open(report_path, encoding="utf-8") as f:
            report = json.load(f)

        assert "result" in report
        assert "sessions" in report
        assert len(report["sessions"]) == 2

        for session_report in report["sessions"]:
            assert set(session_report.keys()) == {
                "name", "signatures", "result", "result_code", "args", "duration"
            }
            assert session_report["result"] == "success"
            assert session_report["result_code"] == 1

        exit_code = nox.tasks.final_reduce(results, config_with_tags)
        assert exit_code == 0

    def test_full_workflow_with_failure_and_stop_on_first_error(
        self, tmp_path: Path
    ) -> None:
        """测试包含失败会话和 --stop-on-first-error 的场景.

        验证：
        - 第一个会话失败后停止执行
        - create_report 正确记录 FAILED 状态
        - final_reduce 返回退出码 1
        """
        noxfile = self._create_temp_noxfile(tmp_path)
        report_path = str(tmp_path / "report.json")

        config = nox._options.options.namespace(
            noxfile=str(noxfile),
            posargs=[],
            sessions=None,
            pythons=(),
            keywords="",
            tags=None,
            stop_on_first_error=True,
            report=report_path,
        )

        module = nox.tasks.load_nox_module(config)
        assert not isinstance(module, int)

        manifest = nox.tasks.discover_manifest(module, config)
        original_sessions = list(manifest._all_sessions)

        mock_sessions = []

        mock_session1 = mock.MagicMock(spec=nox.sessions.SessionRunner)
        mock_result1 = nox.sessions.Result(
            session=mock_session1,
            status=nox.sessions.Status.FAILED,
            reason="Test failure",
            duration=0.1,
        )
        mock_session1.execute.return_value = mock_result1
        mock_session1.name = original_sessions[0].name
        mock_session1.signatures = original_sessions[0].signatures
        mock_session1.func = mock.MagicMock()
        mock_session1.func.call_spec = {}
        mock_session1.func.should_warn = {}
        mock_sessions.append(mock_session1)

        mock_session2 = mock.MagicMock(spec=nox.sessions.SessionRunner)
        mock_result2 = nox.sessions.Result(
            session=mock_session2,
            status=nox.sessions.Status.SUCCESS,
            duration=0.2,
        )
        mock_session2.execute.return_value = mock_result2
        mock_session2.name = original_sessions[1].name
        mock_session2.signatures = original_sessions[1].signatures
        mock_session2.func = mock.MagicMock()
        mock_session2.func.call_spec = {}
        mock_session2.func.should_warn = {}
        mock_sessions.append(mock_session2)

        manifest._queue = mock_sessions

        results = nox.tasks.run_manifest(manifest, config)

        assert len(results) == 1
        assert results[0].status == nox.sessions.Status.FAILED
        assert not mock_session2.execute.called

        nox.tasks.create_report(results, config)

        with open(report_path, encoding="utf-8") as f:
            report = json.load(f)

        assert report["result"] == 0
        assert len(report["sessions"]) == 1
        assert report["sessions"][0]["result"] == "failed"
        assert report["sessions"][0]["result_code"] == 0

        exit_code = nox.tasks.final_reduce(results, config)
        assert exit_code == 1

    def test_full_workflow_mixed_statuses(
        self, tmp_path: Path
    ) -> None:
        """测试混合状态（SUCCESS/SKIPPED/ABORTED/FAILED）的场景.

        验证：
        - SUCCESS 和 SKIPPED 被视为 "通过"
        - FAILED 和 ABORTED 被视为 "失败"
        - final_reduce 正确判断退出码
        - create_report 正确记录所有状态
        """
        noxfile = self._create_temp_noxfile(tmp_path)
        report_path = str(tmp_path / "report.json")

        config = nox._options.options.namespace(
            noxfile=str(noxfile),
            posargs=[],
            sessions=None,
            pythons=(),
            keywords="",
            tags=None,
            stop_on_first_error=False,
            report=report_path,
        )

        module = nox.tasks.load_nox_module(config)
        assert not isinstance(module, int)

        manifest = nox.tasks.discover_manifest(module, config)
        original_sessions = list(manifest._all_sessions)

        test_cases = [
            (nox.sessions.Status.SUCCESS, None, "success", 1, True),
            (nox.sessions.Status.SKIPPED, "Not needed", "skipped", 2, True),
            (nox.sessions.Status.FAILED, "Test error", "failed", 0, False),
            (nox.sessions.Status.ABORTED, "User abort", "aborted", -1, False),
        ]

        mock_sessions = []
        expected_results = []

        for idx, (status, reason, result_str, result_code, is_truthy) in enumerate(test_cases):
            mock_session = mock.MagicMock(spec=nox.sessions.SessionRunner)
            mock_result = nox.sessions.Result(
                session=mock_session,
                status=status,
                reason=reason,
                duration=0.1 * (idx + 1),
            )
            mock_session.execute.return_value = mock_result
            mock_session.name = f"session_{idx}"
            mock_session.signatures = [f"session_{idx}"]
            mock_session.func = mock.MagicMock()
            mock_session.func.call_spec = {}
            mock_session.func.should_warn = {}
            mock_sessions.append(mock_session)
            expected_results.append({
                "status": status,
                "result_str": result_str,
                "result_code": result_code,
                "is_truthy": is_truthy,
            })

        manifest._queue = mock_sessions

        results = nox.tasks.run_manifest(manifest, config)

        assert len(results) == 4

        for idx, result in enumerate(results):
            expected = expected_results[idx]
            assert result.status == expected["status"]
            assert bool(result) == expected["is_truthy"]

        nox.tasks.create_report(results, config)

        with open(report_path, encoding="utf-8") as f:
            report = json.load(f)

        for idx, session_report in enumerate(report["sessions"]):
            expected = expected_results[idx]
            assert session_report["result"] == expected["result_str"]
            assert session_report["result_code"] == expected["result_code"]

        exit_code = nox.tasks.final_reduce(results, config)
        assert exit_code == 1

    def test_full_workflow_all_skipped(
        self, tmp_path: Path
    ) -> None:
        """测试所有会话都被跳过的场景.

        验证：
        - 所有 SKIPPED 会话被视为 "通过"
        - final_reduce 返回退出码 0
        - create_report 正确记录 SKIPPED 状态
        """
        noxfile = self._create_temp_noxfile(tmp_path)
        report_path = str(tmp_path / "report.json")

        config = nox._options.options.namespace(
            noxfile=str(noxfile),
            posargs=[],
            sessions=None,
            pythons=(),
            keywords="",
            tags=None,
            stop_on_first_error=False,
            report=report_path,
        )

        module = nox.tasks.load_nox_module(config)
        assert not isinstance(module, int)

        manifest = nox.tasks.discover_manifest(module, config)
        original_sessions = list(manifest._all_sessions)

        mock_sessions = []
        for session_runner in original_sessions:
            mock_session = mock.MagicMock(spec=nox.sessions.SessionRunner)
            mock_result = nox.sessions.Result(
                session=mock_session,
                status=nox.sessions.Status.SKIPPED,
                reason="Not required",
                duration=0.0,
            )
            mock_session.execute.return_value = mock_result
            mock_session.name = session_runner.name
            mock_session.signatures = session_runner.signatures
            mock_session.func = mock.MagicMock()
            mock_session.func.call_spec = {}
            mock_session.func.should_warn = {}
            mock_sessions.append(mock_session)

        manifest._queue = mock_sessions

        results = nox.tasks.run_manifest(manifest, config)

        for r in results:
            assert r.status == nox.sessions.Status.SKIPPED
            assert bool(r) is True

        exit_code = nox.tasks.final_reduce(results, config)
        assert exit_code == 0

        nox.tasks.create_report(results, config)

        with open(report_path, encoding="utf-8") as f:
            report = json.load(f)

        assert report["result"] == 1
        for session_report in report["sessions"]:
            assert session_report["result"] == "skipped"
            assert session_report["result_code"] == 2
