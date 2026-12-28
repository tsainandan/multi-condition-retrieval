"""Heavy steps run in their own process, so that Linux gets all their memory back."""

import os
from concurrent.futures.process import BrokenProcessPool

import pytest

from mcr.process import in_own_process


def test_runs_in_another_process_and_returns_the_answer():
    assert in_own_process(os.getpid) != os.getpid()
    assert in_own_process(divmod, 7, 2) == (3, 1)


def test_each_call_gets_a_new_process():
    assert in_own_process(os.getpid) != in_own_process(os.getpid)


def test_an_error_inside_stops_the_caller():
    with pytest.raises(ZeroDivisionError):
        in_own_process(divmod, 1, 0)


def test_a_killed_process_is_an_error_not_a_silent_success():
    with pytest.raises(BrokenProcessPool):
        in_own_process(os._exit, 0)
