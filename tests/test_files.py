"""Tests for reading a folder of files into passages (PLAN-7.md, step 4)."""

import time

import pytest

from mcr.files import cut, find_files, passages_of


def test_a_short_text_stays_whole():
    assert cut("One line.\nAnother.") == [(1, "One line.\nAnother.")]


def test_a_text_without_words_has_no_passages():
    assert cut(" \n\n ") == []


def test_long_texts_are_cut_between_paragraphs():
    first, second = "a " * 40 + "end.", "b " * 40 + "end."
    assert cut(f"{first}\n\n{second}", max_words=60) == [(1, first), (3, second)]


def test_a_long_paragraph_is_cut_between_sentences():
    text = "One two three four five. Six seven eight nine ten. Eleven twelve."
    found = [passage for _, passage in cut(text, max_words=11)]
    assert found == ["One two three four five. Six seven eight nine ten.", "Eleven twelve."]


def test_no_word_is_lost_and_no_passage_is_too_long():
    text = " ".join(f"word{i}" for i in range(1000))
    found = [passage for _, passage in cut(text, max_words=70, max_characters=400)]
    assert " ".join(found).split() == text.split()
    assert all(len(p.split()) <= 70 and len(p) <= 400 for p in found)


def test_a_text_without_spaces_is_cut_too():
    found = [passage for _, passage in cut("x" * 950, max_characters=400)]
    assert [len(p) for p in found] == [400, 400, 150]


def test_passages_know_their_line():
    text = "\n".join(f"Line {i} has five words." for i in range(1, 101))
    found = cut(text, max_words=50)
    assert found[0][0] == 1
    for line, passage in found:
        assert passage.startswith(f"Line {line} has")


def test_a_very_long_file_is_cut_quickly():
    text = "Some words in a line.\n" * 200_000  # 4.4 million characters
    start = time.perf_counter()
    found = cut(text)
    assert time.perf_counter() - start < 5
    assert found[-1][0] > 199_000


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "sub" / ".hidden").mkdir(parents=True)
    (tmp_path / "a.txt").write_text("First file.")
    (tmp_path / "sub" / "b.md").write_text("# Second\n\nIts text.")
    (tmp_path / "sub" / ".hidden" / "c.txt").write_text("secret")
    (tmp_path / "picture.png").write_bytes(b"\x89PNG")
    return tmp_path


def test_only_readable_kinds_are_found_and_the_rest_is_counted(folder):
    found, skipped = find_files(folder)
    assert [str(path.relative_to(folder)) for path in found] == ["a.txt", "sub/b.md"]
    assert skipped == {"picture.png": "not text, Markdown or PDF"}


def test_links_to_other_places_are_not_followed(folder, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside") / "private.txt"
    outside.write_text("private")
    (folder / "shortcut.txt").symlink_to(outside)
    found, skipped = find_files(folder)
    assert "shortcut.txt" not in [path.name for path in found]
    assert skipped["shortcut.txt"] == "a link to another place"


def test_passages_name_their_place(folder):
    assert passages_of(folder / "a.txt") == [{"title": "a", "place": "line 1", "text": "First file."}]


def test_a_binary_file_with_a_text_name_is_refused(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"\x00\x01\x02")
    with pytest.raises(ValueError, match="not text"):
        passages_of(tmp_path / "a.txt")


def pdf(path, *pages):
    """A tiny PDF with one line of text on each page."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>"]
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>")
    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 700 Td ({text}) Tj ET"
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out, places = "%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        places.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n"
    table = "".join(f"{place:010d} 00000 n \n" for place in places)
    size = len(objects) + 1
    out += f"xref\n0 {size}\n0000000000 65535 f \n{table}trailer\n<< /Size {size} /Root 1 0 R >>\n"
    path.write_bytes((out + f"startxref\n{out.index('xref')}\n%%EOF").encode())


def test_pages_of_a_pdf_become_passages(tmp_path):
    pdf(tmp_path / "paper.pdf", "Cats sleep a lot.", "", "Dogs bark.")
    assert passages_of(tmp_path / "paper.pdf") == [
        {"title": "paper", "place": "page 1", "text": "Cats sleep a lot."},
        {"title": "paper", "place": "page 3", "text": "Dogs bark."},
    ]


def test_a_file_without_text_and_a_broken_one_are_refused(tmp_path):
    pdf(tmp_path / "scan.pdf", "")
    with pytest.raises(ValueError, match="no text"):
        passages_of(tmp_path / "scan.pdf")
    (tmp_path / "broken.pdf").write_bytes(b"%PDF-1.4 nothing")
    with pytest.raises(ValueError, match="can't be read"):
        passages_of(tmp_path / "broken.pdf")
