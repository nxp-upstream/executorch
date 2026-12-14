# Copyright 2026 NXP
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Selection of the Neutron target for the NXP backend pytest suite.

One pytest run targets exactly one Neutron target, chosen with `--neutron-target=<target>` or the
`NEUTRON_TARGET` env variable. Every target belongs to an architecture, and every architecture has
a pytest marker (see `TARGET_TO_MARKER`). Tests declare the architectures they are eligible for with
these markers. Tests that are not eligible for the selected target are deselected (not skipped).

An architecture marker may take `xfail=<reason>`, e.g. `@pytest.mark.neutron_s_multi(xfail="<issue link>")`.
The test then runs as a strict xfail on the targets of that architecture only.

An architecture marker may instead take `skip=<reason>`, e.g. `@pytest.mark.neutron_s_multi(skip="<reason>")`.
The test is then collected but skipped (not run) on the targets of that architecture only. Use it for tests
which cannot be run at all, e.g. because they crash or hang.

A test must not get both `skip` and `xfail` for the same architecture, neither from one marker nor from
different ones (e.g. `xfail` on the function and `skip` on one parameter). This is checked for all
architectures on every run, not only for the selected one.

Both work on `pytest.param(..., marks=...)` too, so a single parameter can be marked.

The hooks are wired up in `backends/nxp/tests/conftest.py`. The logic lives in this module, which
depends only on `pytest`, so that it can be tested in isolation (see
`generic_tests/test_target_selection.py`).
"""

import os
import re

import pytest

NEUTRON_TARGET_OPTION = "--neutron-target"
NEUTRON_TARGET_ENV_VAR = "NEUTRON_TARGET"
DEFAULT_NEUTRON_TARGET = "imxrt700"

# Maps every supported target to the marker of its architecture. Several targets may share one
# marker. Adding a target means adding one entry here. Adding a new architecture also requires its
# description in `ARCHITECTURE_MARKER_DESCRIPTIONS`.
TARGET_TO_MARKER = {
    "imxrt700": "neutron_c",
    "imx943": "neutron_s_single",
    "imx95": "neutron_s_multi",
}

ARCHITECTURE_MARKER_DESCRIPTIONS = {
    "neutron_c": "the test is eligible for Neutron-C (MCU) targets.",
    "neutron_s_single": "the test is eligible for single-core Neutron-S targets.",
    "neutron_s_multi": "the test is eligible for multi-core Neutron-S targets.",
}

ARCHITECTURE_MARKERS = frozenset(TARGET_TO_MARKER.values())

assert (
    DEFAULT_NEUTRON_TARGET in TARGET_TO_MARKER
), "The default target must be supported."
assert ARCHITECTURE_MARKERS == set(
    ARCHITECTURE_MARKER_DESCRIPTIONS
), "Every architecture marker used in `TARGET_TO_MARKER` needs exactly one description."

# Words which must not appear in a `-m` expression. The target is selected with `--neutron-target`.
_FORBIDDEN_MARK_EXPRESSION_WORDS = frozenset(TARGET_TO_MARKER) | ARCHITECTURE_MARKERS

_TARGET_FIXTURE_NAME = "target"

_XFAIL_KWARG = "xfail"
_SKIP_KWARG = "skip"
_SUPPORTED_MARKER_KWARGS = frozenset({_XFAIL_KWARG, _SKIP_KWARG})


def _usage() -> str:
    mapping = "\n".join(
        f"    {target_name} -> {marker}"
        for target_name, marker in TARGET_TO_MARKER.items()
    )
    return (
        f"Select the Neutron target with `{NEUTRON_TARGET_OPTION}=<target>` or the "
        f"`{NEUTRON_TARGET_ENV_VAR}` env variable (the option wins). The default is "
        f"`{DEFAULT_NEUTRON_TARGET}`.\n"
        f"Supported targets and the architecture markers they select:\n{mapping}\n"
        "Tests which are not eligible for the selected target are deselected automatically. "
        f"Tests without an architecture marker run only on `{DEFAULT_NEUTRON_TARGET}`."
    )


def add_neutron_target_option(parser):
    try:
        parser.addoption(
            NEUTRON_TARGET_OPTION,
            action="store",
            # An empty env variable counts as unset.
            default=os.environ.get(NEUTRON_TARGET_ENV_VAR) or DEFAULT_NEUTRON_TARGET,
            choices=list(TARGET_TO_MARKER),
            help=f"Neutron target to run the tests for. Defaults to the `{NEUTRON_TARGET_ENV_VAR}` "
            f"env variable, or `{DEFAULT_NEUTRON_TARGET}` if it is not set.",
        )
    except ValueError:
        # Already added by a conftest in a parent directory, which uses this same function.
        pass


def configure_neutron_target(config):
    for marker, description in ARCHITECTURE_MARKER_DESCRIPTIONS.items():
        config.addinivalue_line("markers", f"{marker}: {description}")

    # argparse validates `choices` only for values given on the command line, not for the default
    # taken from the env variable.
    selected_target = config.getoption(NEUTRON_TARGET_OPTION)
    if selected_target not in TARGET_TO_MARKER:
        raise pytest.UsageError(
            f"Invalid Neutron target `{selected_target}` taken from the "
            f"`{NEUTRON_TARGET_ENV_VAR}` env variable.\n{_usage()}"
        )

    _check_mark_expression(config.getoption("markexpr", default=""))


def _check_mark_expression(mark_expression: str):
    words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", mark_expression or ""))
    misused = sorted(words & _FORBIDDEN_MARK_EXPRESSION_WORDS)
    if misused:
        raise pytest.UsageError(
            f"The `-m {mark_expression!r}` expression refers to "
            f"{', '.join(f'`{word}`' for word in misused)}. Neutron targets and architecture "
            f"markers cannot be selected with `-m`.\n{_usage()}"
        )


@pytest.fixture
def target(request) -> str:
    """Name of the Neutron target selected for this pytest run, e.g. `imx95`."""
    return request.config.getoption(NEUTRON_TARGET_OPTION)


def _get_architecture_markers(item) -> set[str]:
    return {marker.name for marker in item.iter_markers()} & ARCHITECTURE_MARKERS


def _has_invalid_marker_arguments(item) -> bool:
    """Whether an architecture marker of the item has arguments other than one of `xfail=<reason>`
    or `skip=<reason>`.
    """
    for marker in item.iter_markers():
        if marker.name not in ARCHITECTURE_MARKERS:
            continue
        if marker.args or set(marker.kwargs) - _SUPPORTED_MARKER_KWARGS:
            return True
        for reason in marker.kwargs.values():
            if not isinstance(reason, str) or not reason.strip():
                return True
    return False


def _get_skip_and_xfail_conflicts(item) -> list[str]:
    """Names of the architecture markers for which the item gets both `skip=` and `xfail=`. The
    arguments of all markers of one name are combined, i.e. of the class, function and parameter
    markers, so a conflict between different markers is found too.
    """
    kwargs_per_marker: dict[str, set[str]] = {}
    for marker in item.iter_markers():
        if marker.name in ARCHITECTURE_MARKERS:
            kwargs_per_marker.setdefault(marker.name, set()).update(marker.kwargs)
    return sorted(
        name
        for name, kwargs in kwargs_per_marker.items()
        if _SUPPORTED_MARKER_KWARGS <= kwargs
    )


def _get_marker_reason(item, marker_name: str, kwarg: str) -> str | None:
    """The `kwarg` reason given to the `marker_name` marker of the item, if any. The closest marker
    wins, i.e. a parameter marker before a function marker before a class marker.
    """
    for marker in item.iter_markers(name=marker_name):
        if kwarg in marker.kwargs:
            return marker.kwargs[kwarg]
    return None


def select_tests_for_neutron_target(config, items):
    """Validate the architecture markers and deselect the tests not eligible for the target."""
    item_markers = [(item, _get_architecture_markers(item)) for item in items]

    # A test with any architecture marker must take the `target` fixture. Otherwise it would
    # silently run with the default target and report a false pass. Only unmarked tests (which run
    # only on the default target) may omit it. Checked on every run, also with the default target,
    # so the mistake is caught early.
    offenders = [
        item.nodeid
        for item, markers in item_markers
        if markers and _TARGET_FIXTURE_NAME not in getattr(item, "fixturenames", ())
    ]
    if offenders:
        raise pytest.UsageError(
            "These tests have a Neutron architecture marker, but do not take the "
            f"`{_TARGET_FIXTURE_NAME}` fixture. They would run with the default target "
            f"`{DEFAULT_NEUTRON_TARGET}` instead. Add a `{_TARGET_FIXTURE_NAME}` argument and use "
            "it in the test:\n" + "\n".join(f"    {nodeid}" for nodeid in offenders)
        )

    invalid = [
        item.nodeid for item, _ in item_markers if _has_invalid_marker_arguments(item)
    ]
    if invalid:
        raise pytest.UsageError(
            "These tests pass unsupported arguments to a Neutron architecture marker. The only "
            f"supported arguments are `{_XFAIL_KWARG}=<non-empty reason>` or "
            f"`{_SKIP_KWARG}=<non-empty reason>`:\n"
            + "\n".join(f"    {nodeid}" for nodeid in invalid)
        )

    # Checked for all architectures, not just the selected one, so the mistake is caught early.
    conflicts = [
        (item.nodeid, names)
        for item, _ in item_markers
        if (names := _get_skip_and_xfail_conflicts(item))
    ]
    if conflicts:
        raise pytest.UsageError(
            f"These tests get both `{_SKIP_KWARG}=` and `{_XFAIL_KWARG}=` for the same Neutron "
            "architecture marker, possibly from different markers (e.g. on the function and on a "
            "parameter). Use only one of them:\n"
            + "\n".join(
                f"    {nodeid} ({', '.join(names)})" for nodeid, names in conflicts
            )
        )

    selected_target = config.getoption(NEUTRON_TARGET_OPTION)
    selected_marker = TARGET_TO_MARKER[selected_target]

    kept, dropped = [], []
    for item, markers in item_markers:
        if markers:
            keep = selected_marker in markers
        else:
            # Interim policy: unmarked tests are exclusive to the default target.
            keep = selected_target == DEFAULT_NEUTRON_TARGET
        (kept if keep else dropped).append(item)

    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept

    # At most one of `skip` and `xfail` applies to an item, see the conflict check above.
    for item in kept:
        skip_reason = _get_marker_reason(item, selected_marker, _SKIP_KWARG)
        if skip_reason is not None:
            item.add_marker(pytest.mark.skip(reason=skip_reason))

        xfail_reason = _get_marker_reason(item, selected_marker, _XFAIL_KWARG)
        if xfail_reason is not None:
            # Strict, so a test that starts passing after the bug is fixed is reported as a failure.
            item.add_marker(pytest.mark.xfail(reason=xfail_reason, strict=True))
