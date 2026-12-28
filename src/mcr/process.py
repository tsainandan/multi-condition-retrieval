"""Run a heavy step in its own process. A process that has trained a model keeps gigabytes until it ends."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context


def in_own_process(function, *args):
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        return pool.submit(function, *args).result()
