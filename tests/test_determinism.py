"""The --deterministic_frontend flag in full benchmark runs."""

from types import SimpleNamespace

import pytest

from vidmap.configuration.dump import config_to_dict
from vidmap.configuration.names import benchmark_config_pair_slug, frontend_storage_slug


def _full_run_frontend(monkeypatch, *flags, overrides=()):
    from vidmap.benchmark.cli import (
        build_parser,
        config_from_args,
        frontend_config_for_mapping,
        validate_stage_arguments,
    )

    monkeypatch.setenv("VIDMAP_DETERMINISTIC_BOOTSTRAPPED", "1")
    parser = build_parser()
    args = parser.parse_args(["--frontend-conf", "uncalib/base", *flags])
    validate_stage_arguments(parser, args)
    return frontend_config_for_mapping(args, config_from_args(args, overrides))


def test_full_benchmark_run_accepts_deterministic_frontend_in_its_own_directories(monkeypatch, caplog):
    default = _full_run_frontend(monkeypatch)
    deterministic = _full_run_frontend(monkeypatch, "--deterministic_frontend")
    assert deterministic.run.deterministic_frontend is True
    # The flag changes how the run executes, not the frontend config.
    assert config_to_dict(deterministic.pipeline) == config_to_dict(default.pipeline)
    assert frontend_storage_slug(default) == "uncalib-base"
    assert frontend_storage_slug(deterministic) == "uncalib-base-deterministic"
    assert benchmark_config_pair_slug(deterministic, "base") == "uncalib-base-deterministic_base"
    # Without single-threaded GP and BA, only the frontend repeats.
    assert "profile=byte_check" in caplog.text
    caplog.clear()
    _full_run_frontend(monkeypatch, "--deterministic_frontend", overrides=("reproducibility.profile=byte_check",))
    assert "profile=byte_check" not in caplog.text


def test_config_names_cannot_take_the_deterministic_suffix():
    for name in ("uncalib/base-deterministic", "uncalib/deterministic"):
        conf = SimpleNamespace(name=name, run=SimpleNamespace(deterministic_frontend=False))
        with pytest.raises(ValueError, match="reserved suffix"):
            frontend_storage_slug(conf)
