"""Tests for the search page's server (PLAN-7.md), with a made-up library."""

import http.client
import json
import threading

import pytest

from mcr.page import make_server


class Library:
    def names(self):
        return ["pets"]

    def size(self, name):
        return 3

    def search(self, name, words, show, deep=False):
        if words == "break":
            raise RuntimeError("the graphics card is full")
        if words == "?!":
            raise ValueError("no words")
        if words == "how":
            yield {"show": show, "deep": deep}
            return
        yield {"name": "first", "seconds": 1.0, "last": False, "results": [{"title": "<b>Cats</b>"}]}
        yield {"name": "read 3", "seconds": 2.0, "last": True, "results": []}


@pytest.fixture
def ask():
    server = make_server(Library(), port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def get(path, **headers):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        connection.request("GET", path, headers=headers)
        answer = connection.getresponse()
        return answer.status, answer.read().decode()

    get.server = server
    yield get
    server.shutdown()
    server.server_close()


def test_only_this_computer_is_served(ask):
    assert ask.server.server_address[0] == "127.0.0.1"
    assert ask("/collections", Host="evil.example")[0] == 403
    assert ask("/collections", Host="localhost:8000")[0] == 200


def test_the_page_and_the_collections_are_there(ask):
    status, page = ask("/")
    assert status == 200 and "Search with several conditions" in page
    assert json.loads(ask("/collections")[1]) == [{"name": "pets", "size": 3}]


def test_a_search_sends_every_list(ask):
    status, lines = ask("/search?q=cats+and+dogs&in=pets")
    steps = [json.loads(line) for line in lines.splitlines()]
    assert status == 200 and [step["name"] for step in steps] == ["first", "read 3"]


def test_bad_requests_get_an_explanation(ask):
    assert ask("/search?q=+&in=pets") == (400, "the search is empty")
    assert ask("/search?q=cats&in=cars") == (404, 'there is no collection "cars"')
    assert ask("/etc/passwd")[0] == 404


def test_a_search_that_fails_says_so(ask, capfd):
    _status, lines = ask("/search?q=break&in=pets")
    assert json.loads(lines) == {"problem": "the graphics card is full"}
    assert ask("/collections")[0] == 200  # the server still works


def test_nothing_that_was_searched_is_written_down(ask, capfd):
    ask("/search?q=secret&in=pets")
    assert "secret" not in "".join(capfd.readouterr())


def test_a_search_that_cannot_be_done_is_no_crash(ask, capfd):
    assert json.loads(ask("/search?q=%3F%21&in=pets")[1]) == {"problem": "no words"}
    assert "Traceback" not in "".join(capfd.readouterr())


def test_a_deep_search_is_asked_for_and_shows_more(ask):
    assert json.loads(ask("/search?q=how&in=pets")[1]) == {"show": 20, "deep": False}
    assert json.loads(ask("/search?q=how&in=pets&deep=1")[1]) == {"show": 100, "deep": True}
