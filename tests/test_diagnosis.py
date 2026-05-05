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

import sys
from pathlib import Path
from textwrap import dedent
from unittest import mock

import pytest

import nox
import nox.diagnosis
from nox import _options
from nox.diagnosis import (
    Diagnostic,
    DiagnosisCheckType,
    DiagnosisLevel,
    DiagnosisResult,
    run_project_diagnosis,
)


def test_diagnosis_level_enum() -> None:
    assert DiagnosisLevel.INFO.value == "info"
    assert DiagnosisLevel.WARNING.value == "warning"
    assert DiagnosisLevel.ERROR.value == "error"


def test_diagnosis_check_type_enum() -> None:
    assert DiagnosisCheckType.INTERPRETER.value == "interpreter"
    assert DiagnosisCheckType.VIRTUALENV.value == "virtualenv"
    assert DiagnosisCheckType.DEPENDENCY_LOCK.value == "dependency_lock"
    assert DiagnosisCheckType.EXTERNAL_COMMAND.value == "external_command"
    assert DiagnosisCheckType.ENVIRONMENT_VARIABLE.value == "environment_variable"
    assert DiagnosisCheckType.CACHE_DIRECTORY.value == "cache_directory"
    assert DiagnosisCheckType.CONFIGURATION.value == "configuration"


def test_diagnosis_result_serialize() -> None:
    result = DiagnosisResult(
        level=DiagnosisLevel.WARNING,
        check_type=DiagnosisCheckType.INTERPRETER,
        message="Test message",
        fix_suggestions=["Fix 1", "Fix 2"],
        context={"key": "value"},
    )

    serialized = result.serialize()

    assert serialized == {
        "level": "warning",
        "check_type": "interpreter",
        "message": "Test message",
        "fix_suggestions": ["Fix 1", "Fix 2"],
        "context": {"key": "value"},
    }


def test_diagnostic_add_result() -> None:
    diagnostic = Diagnostic()

    diagnostic.add_result(
        DiagnosisLevel.ERROR,
        DiagnosisCheckType.VIRTUALENV,
        "Test error",
        fix_suggestions=["Fix it"],
        context={"test": True},
    )

    assert len(diagnostic.results) == 1
    assert diagnostic.results[0].level == DiagnosisLevel.ERROR
    assert diagnostic.results[0].message == "Test error"


def test_diagnostic_has_errors() -> None:
    diagnostic = Diagnostic()
    assert not diagnostic.has_errors()

    diagnostic.add_result(DiagnosisLevel.WARNING, DiagnosisCheckType.INTERPRETER, "Warning")
    assert not diagnostic.has_errors()

    diagnostic.add_result(DiagnosisLevel.ERROR, DiagnosisCheckType.VIRTUALENV, "Error")
    assert diagnostic.has_errors()


def test_diagnostic_has_warnings() -> None:
    diagnostic = Diagnostic()
    assert not diagnostic.has_warnings()

    diagnostic.add_result(DiagnosisLevel.INFO, DiagnosisCheckType.INTERPRETER, "Info")
    assert not diagnostic.has_warnings()

    diagnostic.add_result(DiagnosisLevel.WARNING, DiagnosisCheckType.VIRTUALENV, "Warning")
    assert diagnostic.has_warnings()


def test_diagnostic_get_results() -> None:
    diagnostic = Diagnostic()
    diagnostic.add_result(DiagnosisLevel.ERROR, DiagnosisCheckType.INTERPRETER, "Error 1")
    diagnostic.add_result(DiagnosisLevel.WARNING, DiagnosisCheckType.VIRTUALENV, "Warning")
    diagnostic.add_result(DiagnosisLevel.ERROR, DiagnosisCheckType.CONFIGURATION, "Error 2")

    all_errors = diagnostic.get_results(level=DiagnosisLevel.ERROR)
    assert len(all_errors) == 2
    assert all(r.level == DiagnosisLevel.ERROR for r in all_errors)

    interpreter_results = diagnostic.get_results(check_type=DiagnosisCheckType.INTERPRETER)
    assert len(interpreter_results) == 1
    assert interpreter_results[0].check_type == DiagnosisCheckType.INTERPRETER


def test_diagnostic_serialize() -> None:
    diagnostic = Diagnostic()
    diagnostic.add_result(DiagnosisLevel.ERROR, DiagnosisCheckType.INTERPRETER, "Error")
    diagnostic.add_result(DiagnosisLevel.WARNING, DiagnosisCheckType.VIRTUALENV, "Warning")
    diagnostic.add_result(DiagnosisLevel.INFO, DiagnosisCheckType.CONFIGURATION, "Info")

    serialized = diagnostic.serialize()

    assert serialized["summary"]["total"] == 3
    assert serialized["summary"]["errors"] == 1
    assert serialized["summary"]["warnings"] == 1
    assert serialized["summary"]["infos"] == 1


def test_check_interpreter_version_valid() -> None:
    diagnostic = Diagnostic()
    diagnostic.check_interpreter_version(interpreter=sys.executable)

    assert len(diagnostic.results) == 0 or all(
        r.level != DiagnosisLevel.ERROR for r in diagnostic.results
    )


def test_check_interpreter_version_invalid() -> None:
    diagnostic = Diagnostic()
    diagnostic.check_interpreter_version(interpreter="/nonexistent/python")

    errors = diagnostic.get_results(level=DiagnosisLevel.ERROR)
    assert len(errors) == 1
    assert "not found" in errors[0].message.lower()


def test_check_virtualenv_not_exists(tmp_path: Path) -> None:
    envdir = tmp_path / "nonexistent_venv"
    diagnostic = Diagnostic()
    diagnostic.check_virtualenv(str(envdir))

    infos = diagnostic.get_results(level=DiagnosisLevel.INFO)
    assert len(infos) == 1
    assert "does not exist" in infos[0].message.lower()


def test_check_virtualenv_is_file(tmp_path: Path) -> None:
    envdir = tmp_path / "not_a_dir"
    envdir.write_text("I am a file", encoding="utf-8")

    diagnostic = Diagnostic()
    diagnostic.check_virtualenv(str(envdir))

    errors = diagnostic.get_results(level=DiagnosisLevel.ERROR)
    assert len(errors) == 1
    assert "not a directory" in errors[0].message.lower()


def test_check_virtualenv_corrupted(tmp_path: Path) -> None:
    envdir = tmp_path / "corrupted_venv"
    envdir.mkdir()

    diagnostic = Diagnostic()
    diagnostic.check_virtualenv(str(envdir))

    warnings = diagnostic.get_results(level=DiagnosisLevel.WARNING)
    assert len(warnings) >= 1


def test_check_dependency_lock_no_files(tmp_path: Path) -> None:
    diagnostic = Diagnostic()
    diagnostic.check_dependency_lock(str(tmp_path))

    infos = diagnostic.get_results(level=DiagnosisLevel.INFO)
    assert len(infos) == 1
    assert "no dependency lock" in infos[0].message.lower()


def test_check_dependency_lock_with_files(tmp_path: Path) -> None:
    (tmp_path / "requirements.txt").write_text("pytest", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[project]", encoding="utf-8")

    diagnostic = Diagnostic()
    diagnostic.check_dependency_lock(str(tmp_path))

    infos = diagnostic.get_results(level=DiagnosisLevel.INFO)
    assert len(infos) == 1
    assert "found" in infos[0].message.lower()


def test_check_external_command_exists() -> None:
    diagnostic = Diagnostic()
    diagnostic.check_external_command("python")

    infos = diagnostic.get_results(level=DiagnosisLevel.INFO)
    assert len(infos) == 1
    assert "found" in infos[0].message.lower()


def test_check_external_command_not_exists() -> None:
    diagnostic = Diagnostic()
    diagnostic.check_external_command("nonexistent_command_xyz123")

    warnings = diagnostic.get_results(level=DiagnosisLevel.WARNING)
    assert len(warnings) == 1
    assert "not found" in warnings[0].message.lower()


def test_check_external_command_required_not_exists() -> None:
    diagnostic = Diagnostic()
    diagnostic.check_external_command("nonexistent_command_xyz123", required=True)

    errors = diagnostic.get_results(level=DiagnosisLevel.ERROR)
    assert len(errors) == 1


def test_check_environment_variable_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_VAR", "test_value")

    diagnostic = Diagnostic()
    diagnostic.check_environment_variable("TEST_VAR")

    infos = diagnostic.get_results(level=DiagnosisLevel.INFO)
    assert len(infos) == 1
    assert "is set" in infos[0].message.lower()


def test_check_environment_variable_not_set_optional() -> None:
    diagnostic = Diagnostic()
    diagnostic.check_environment_variable("NONEXISTENT_VAR_12345")

    infos = diagnostic.get_results(level=DiagnosisLevel.INFO)
    assert len(infos) == 1
    assert "not set" in infos[0].message.lower()


def test_check_environment_variable_not_set_required() -> None:
    diagnostic = Diagnostic()
    diagnostic.check_environment_variable("NONEXISTENT_VAR_12345", required=True)

    errors = diagnostic.get_results(level=DiagnosisLevel.ERROR)
    assert len(errors) == 1


def test_check_environment_variable_unexpected_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_VAR", "actual_value")

    diagnostic = Diagnostic()
    diagnostic.check_environment_variable("TEST_VAR", expected_value="expected_value")

    warnings = diagnostic.get_results(level=DiagnosisLevel.WARNING)
    assert len(warnings) == 1
    assert "unexpected value" in warnings[0].message.lower()


def test_check_cache_directory_not_exists(tmp_path: Path) -> None:
    cache_dir = tmp_path / "nonexistent_cache"

    diagnostic = Diagnostic()
    diagnostic.check_cache_directory(str(cache_dir))

    infos = diagnostic.get_results(level=DiagnosisLevel.INFO)
    assert len(infos) == 1
    assert "does not exist" in infos[0].message.lower()


def test_check_cache_directory_is_file(tmp_path: Path) -> None:
    cache_file = tmp_path / "not_a_dir"
    cache_file.write_text("I am a file", encoding="utf-8")

    diagnostic = Diagnostic()
    diagnostic.check_cache_directory(str(cache_file))

    errors = diagnostic.get_results(level=DiagnosisLevel.ERROR)
    assert len(errors) == 1
    assert "not a directory" in errors[0].message.lower()


def test_check_noxfile_configuration_valid(tmp_path: Path) -> None:
    noxfile = tmp_path / "noxfile.py"
    noxfile.write_text(
        dedent(
            """
        import nox

        @nox.session
        def test(session):
            pass
        """
        ),
        encoding="utf-8",
    )

    diagnostic = Diagnostic()
    diagnostic.check_noxfile_configuration(str(noxfile))

    infos = diagnostic.get_results(level=DiagnosisLevel.INFO)
    assert len(infos) == 1
    assert "valid" in infos[0].message.lower()


def test_check_noxfile_configuration_not_found(tmp_path: Path) -> None:
    noxfile = tmp_path / "nonexistent_noxfile.py"

    diagnostic = Diagnostic()
    diagnostic.check_noxfile_configuration(str(noxfile))

    errors = diagnostic.get_results(level=DiagnosisLevel.ERROR)
    assert len(errors) == 1
    assert "not found" in errors[0].message.lower()


def test_check_noxfile_configuration_syntax_error(tmp_path: Path) -> None:
    noxfile = tmp_path / "noxfile.py"
    noxfile.write_text(
        dedent(
            """
        import nox

        @nox.session
        def test(session)
            pass
        """
        ),
        encoding="utf-8",
    )

    diagnostic = Diagnostic()
    diagnostic.check_noxfile_configuration(str(noxfile))

    errors = diagnostic.get_results(level=DiagnosisLevel.ERROR)
    assert len(errors) == 1
    assert "syntax error" in errors[0].message.lower()


def test_check_noxfile_configuration_missing_import(tmp_path: Path) -> None:
    noxfile = tmp_path / "noxfile.py"
    noxfile.write_text(
        dedent(
            """
        def test(session):
            pass
        """
        ),
        encoding="utf-8",
    )

    diagnostic = Diagnostic()
    diagnostic.check_noxfile_configuration(str(noxfile))

    warnings = diagnostic.get_results(level=DiagnosisLevel.WARNING)
    assert len(warnings) == 1
    assert "does not import" in warnings[0].message.lower()


def test_run_project_diagnosis_disabled(tmp_path: Path) -> None:
    noxfile = tmp_path / "noxfile.py"
    noxfile.write_text("import nox", encoding="utf-8")

    config = _options.options.namespace(
        diagnosis=False,
        noxfile=str(noxfile),
        envdir=str(tmp_path / ".nox"),
    )

    diagnostic = run_project_diagnosis(config)

    assert len(diagnostic.results) == 0


def test_run_project_diagnosis_enabled(tmp_path: Path) -> None:
    noxfile = tmp_path / "noxfile.py"
    noxfile.write_text("import nox", encoding="utf-8")

    config = _options.options.namespace(
        diagnosis=True,
        noxfile=str(noxfile),
        envdir=str(tmp_path / ".nox"),
    )

    with mock.patch("nox.diagnosis.logger", autospec=True):
        diagnostic = run_project_diagnosis(config)

    assert len(diagnostic.results) > 0


def test_session_decorator_with_diagnosis_checks() -> None:
    @nox.session(diagnosis_checks=["virtualenv", "interpreter"])
    def test_session(session):
        pass

    assert test_session.diagnosis_checks == ["virtualenv", "interpreter"]


def test_session_decorator_without_diagnosis_checks() -> None:
    @nox.session
    def test_session(session):
        pass

    assert test_session.diagnosis_checks is None


def test_func_copy_preserves_diagnosis_checks() -> None:
    @nox.session(diagnosis_checks=["virtualenv"])
    def original(session):
        pass

    copied = original.copy(name="copied")

    assert copied.diagnosis_checks == ["virtualenv"]


def test_diagnosis_options_in_namespace() -> None:
    config = _options.options.namespace(
        diagnosis=True,
        diagnosis_checks=["interpreter", "virtualenv"],
        error_on_diagnosis_warning=True,
    )

    assert config.diagnosis is True
    assert config.diagnosis_checks == ["interpreter", "virtualenv"]
    assert config.error_on_diagnosis_warning is True


def test_noxfile_options_includes_diagnosis() -> None:
    noxfile_options = _options.options.noxfile_namespace()

    assert hasattr(noxfile_options, "diagnosis")
    assert hasattr(noxfile_options, "diagnosis_checks")
    assert hasattr(noxfile_options, "error_on_diagnosis_warning")
    assert hasattr(noxfile_options, "session_diagnosis_checks")


def test_diagnosis_default_is_false() -> None:
    config = _options.options.namespace()

    assert config.diagnosis is False


def test_run_project_diagnosis_task_returns_manifest_on_success(
    tmp_path: Path,
) -> None:
    from nox import tasks
    from nox.manifest import Manifest

    noxfile = tmp_path / "noxfile.py"
    noxfile.write_text("import nox", encoding="utf-8")

    config = _options.options.namespace(
        diagnosis=False,
        noxfile=str(noxfile),
        envdir=str(tmp_path / ".nox"),
    )

    manifest = mock.Mock(spec=Manifest)
    result = tasks.run_project_diagnosis_task(manifest, config)

    assert result is manifest


def test_run_project_diagnosis_task_returns_exit_code_on_error(
    tmp_path: Path,
) -> None:
    from nox import tasks
    from nox.diagnosis import Diagnostic, DiagnosisCheckType, DiagnosisLevel

    noxfile = tmp_path / "noxfile.py"
    noxfile.write_text("import nox", encoding="utf-8")

    config = _options.options.namespace(
        diagnosis=True,
        noxfile=str(noxfile),
        envdir=str(tmp_path / ".nox"),
    )

    manifest = mock.Mock()

    diagnostic_with_error = Diagnostic(config)
    diagnostic_with_error.add_result(
        DiagnosisLevel.ERROR,
        DiagnosisCheckType.CONFIGURATION,
        "Test error",
    )

    with mock.patch(
        "nox.tasks.diagnosis.run_project_diagnosis", return_value=diagnostic_with_error
    ):
        result = tasks.run_project_diagnosis_task(manifest, config)

    assert result == 2


def test_run_project_diagnosis_task_warning_treated_as_error(
    tmp_path: Path,
) -> None:
    from nox import tasks
    from nox.diagnosis import Diagnostic, DiagnosisCheckType, DiagnosisLevel

    noxfile = tmp_path / "noxfile.py"
    noxfile.write_text("import nox", encoding="utf-8")

    config = _options.options.namespace(
        diagnosis=True,
        noxfile=str(noxfile),
        envdir=str(tmp_path / ".nox"),
        error_on_diagnosis_warning=True,
    )

    manifest = mock.Mock()

    diagnostic_with_warning = Diagnostic(config)
    diagnostic_with_warning.add_result(
        DiagnosisLevel.WARNING,
        DiagnosisCheckType.CONFIGURATION,
        "Test warning",
    )

    with mock.patch(
        "nox.tasks.diagnosis.run_project_diagnosis",
        return_value=diagnostic_with_warning,
    ):
        result = tasks.run_project_diagnosis_task(manifest, config)

    assert result == 2


def test_run_manifest_diagnosis_error_fails_session(
    tmp_path: Path,
) -> None:
    import nox
    from nox import tasks
    from nox.diagnosis import Diagnostic, DiagnosisCheckType, DiagnosisLevel
    from nox.manifest import Manifest
    from nox.sessions import SessionRunner, Status

    nox.registry.reset()

    @nox.session
    def test_session(session):
        pass

    noxfile = tmp_path / "noxfile.py"
    noxfile.write_text("import nox", encoding="utf-8")

    config = _options.options.namespace(
        diagnosis=True,
        noxfile=str(noxfile),
        envdir=str(tmp_path / ".nox"),
        posargs=[],
    )

    functions = nox.registry.get()
    manifest = Manifest(functions, config, None)

    diagnostic_with_error = Diagnostic(config)
    diagnostic_with_error.add_result(
        DiagnosisLevel.ERROR,
        DiagnosisCheckType.VIRTUALENV,
        "Test error",
    )

    with mock.patch(
        "nox.tasks.diagnosis.run_session_diagnosis",
        return_value=diagnostic_with_error,
    ):
        results = tasks.run_manifest(manifest, config)

    assert len(results) == 1
    assert results[0].status == Status.FAILED
    assert "diagnosis" in results[0].reason.lower()


def test_workflow_includes_diagnosis_task() -> None:
    from nox._cli import execute_workflow

    import inspect

    source = inspect.getsource(execute_workflow)

    assert "run_project_diagnosis_task" in source


@pytest.fixture
def simple_noxfile(tmp_path: Path) -> Path:
    noxfile = tmp_path / "noxfile.py"
    noxfile.write_text(
        """
import nox

@nox.session(venv_backend="none")
def hello(session):
    session.log("Hello, world!")

@nox.session(venv_backend="none")
def greet(session):
    session.log("Greetings!")
""",
        encoding="utf-8",
    )
    return noxfile


class TestDiagnosisCliIntegration:
    def test_diagnosis_default_disabled(
        self, tmp_path: Path, simple_noxfile: Path
    ) -> None:
        import nox

        nox.registry.reset()

        with mock.patch("sys.argv", ["nox", "-f", str(simple_noxfile), "-s", "hello"]):
            with mock.patch("sys.exit") as sys_exit:
                nox.main()

        sys_exit.assert_called_once_with(0)

    def test_diagnosis_enabled_via_cli(
        self, tmp_path: Path, simple_noxfile: Path
    ) -> None:
        import nox

        nox.registry.reset()

        with mock.patch(
            "sys.argv",
            ["nox", "-f", str(simple_noxfile), "-s", "hello", "--diagnosis"],
        ):
            with mock.patch("sys.exit") as sys_exit:
                with mock.patch("nox.diagnosis.run_project_diagnosis") as mock_diagnosis:
                    from nox.diagnosis import Diagnostic

                    mock_diagnosis.return_value = Diagnostic(mock.MagicMock())
                    nox.main()

        sys_exit.assert_called_once_with(0)
        mock_diagnosis.assert_called_once()

    def test_diagnosis_short_flag(
        self, tmp_path: Path, simple_noxfile: Path
    ) -> None:
        import nox

        nox.registry.reset()

        with mock.patch("sys.argv", ["nox", "-f", str(simple_noxfile), "-s", "hello", "-D"]):
            with mock.patch("sys.exit") as sys_exit:
                with mock.patch("nox.diagnosis.run_project_diagnosis") as mock_diagnosis:
                    from nox.diagnosis import Diagnostic

                    mock_diagnosis.return_value = Diagnostic(mock.MagicMock())
                    nox.main()

        sys_exit.assert_called_once_with(0)
        mock_diagnosis.assert_called_once()

    def test_no_diagnosis_flag_override(
        self, tmp_path: Path, simple_noxfile: Path
    ) -> None:
        import nox

        nox.registry.reset()

        with mock.patch(
            "sys.argv",
            ["nox", "-f", str(simple_noxfile), "-s", "hello", "--no-diagnosis"],
        ):
            with mock.patch("sys.exit") as sys_exit:
                with mock.patch("nox.diagnosis.run_project_diagnosis") as mock_diagnosis:
                    from nox.diagnosis import Diagnostic

                    mock_diagnosis.return_value = Diagnostic(mock.MagicMock())
                    nox.main()

        sys_exit.assert_called_once_with(0)
        mock_diagnosis.assert_called_once()
        config_arg = mock_diagnosis.call_args[0][0]
        assert not getattr(config_arg, "diagnosis", False)

    def test_report_includes_diagnosis_when_enabled(
        self, tmp_path: Path, simple_noxfile: Path
    ) -> None:
        import json

        import nox
        from nox.diagnosis import Diagnostic, DiagnosisCheckType, DiagnosisLevel

        nox.registry.reset()
        report_path = tmp_path / "report.json"

        with mock.patch(
            "sys.argv",
            [
                "nox",
                "-f",
                str(simple_noxfile),
                "-s",
                "hello",
                "--diagnosis",
                "--report",
                str(report_path),
            ],
        ):
            with mock.patch("sys.exit") as sys_exit:
                with mock.patch("nox.diagnosis.run_project_diagnosis") as mock_project_diagnosis:
                    from nox._options import options as _options

                    config = _options.namespace(
                        diagnosis=True,
                        noxfile=str(simple_noxfile),
                        envdir=str(tmp_path / ".nox"),
                    )
                    diagnostic = Diagnostic(config)
                    diagnostic.add_result(
                        DiagnosisLevel.INFO,
                        DiagnosisCheckType.INTERPRETER,
                        "Python version OK",
                    )
                    mock_project_diagnosis.return_value = diagnostic

                    with mock.patch("nox.diagnosis.run_session_diagnosis") as mock_session_diagnosis:
                        session_diagnostic = Diagnostic(config)
                        session_diagnostic.add_result(
                            DiagnosisLevel.INFO,
                            DiagnosisCheckType.VIRTUALENV,
                            "Session venv OK",
                        )
                        mock_session_diagnosis.return_value = session_diagnostic

                        nox.main()

        sys_exit.assert_called_once_with(0)
        assert report_path.exists()

        with open(report_path, "r", encoding="utf-8") as f:
            report_data = json.load(f)

        assert "result" in report_data
        assert "sessions" in report_data
        assert "diagnosis" in report_data
        assert "project" in report_data["diagnosis"]
        assert "results" in report_data["diagnosis"]["project"]

        assert len(report_data["sessions"]) == 1
        assert "diagnosis" in report_data["sessions"][0]
        assert "results" in report_data["sessions"][0]["diagnosis"]

    def test_report_without_diagnosis_has_no_diagnosis_field(
        self, tmp_path: Path, simple_noxfile: Path
    ) -> None:
        import json

        import nox

        nox.registry.reset()
        report_path = tmp_path / "report.json"

        with mock.patch(
            "sys.argv",
            [
                "nox",
                "-f",
                str(simple_noxfile),
                "-s",
                "hello",
                "--report",
                str(report_path),
            ],
        ):
            with mock.patch("sys.exit") as sys_exit:
                nox.main()

        sys_exit.assert_called_once_with(0)
        assert report_path.exists()

        with open(report_path, "r", encoding="utf-8") as f:
            report_data = json.load(f)

        assert "result" in report_data
        assert "sessions" in report_data
        assert "diagnosis" not in report_data
        assert "diagnosis" not in report_data["sessions"][0]

    def test_diagnosis_options_help_output(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        import nox

        nox.registry.reset()

        with mock.patch("sys.argv", ["nox", "--help"]):
            with mock.patch("sys.exit") as sys_exit:
                with mock.patch("nox.workflow.execute") as execute:
                    nox.main()

        out, _ = capsys.readouterr()
        sys_exit.assert_not_called()
        execute.assert_not_called()

        assert "--diagnosis" in out or "-D" in out
        assert "--no-diagnosis" in out
        assert "--diagnosis-checks" in out
        assert "--error-on-diagnosis-warning" in out
