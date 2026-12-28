"""Reading and cutting uploaded documents."""
import io

import pytest
from pypdf import PdfWriter

import uploads
from uploads import DocumentError, build_passages, cut_into_passages, read_document


def words(text):
    """Stand-in for the embedding model's token counter."""
    return len(text.split())


def test_text_file_is_split_on_blank_lines():
    assert read_document("a.txt", b"Title\r\n\r\nFirst\nline.") == [("a.txt", ["Title", "First line."])]


def test_old_windows_encoding_is_read():
    assert read_document("a.txt", "Café".encode("cp1252"))[0][1] == ["Café"]


def test_unreadable_files_give_a_clear_message():
    blank = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(100, 100)
    writer.write(blank)
    for name, data in [("a.txt", b"  \n "), ("scan.pdf", blank.getvalue()), ("bad.pdf", b"not a pdf")]:
        with pytest.raises(DocumentError, match=name):
            read_document(name, data)


def test_password_protected_pdf_is_refused():
    file, writer = io.BytesIO(), PdfWriter()
    writer.add_blank_page(100, 100)
    writer.encrypt("secret", algorithm="RC4-128")
    writer.write(file)
    with pytest.raises(DocumentError, match="password"):
        read_document("a.pdf", file.getvalue())


def test_passages_fit_the_limit_and_lose_no_sentence():
    long = " ".join(f"Sentence number {i} has exactly seven words." for i in range(100))
    passages = cut_into_passages(["Heading", long, "The end."], words)
    assert all(words(p) <= uploads.PASSAGE_TOKENS for p in passages)
    assert all(any(f"number {i} has" in p for p in passages) for i in range(100))
    assert "Heading" in passages[0] and passages[-1].endswith("The end.")


def test_short_neighbours_are_joined():
    assert cut_into_passages(["Heading", "A short paragraph."], words) == ["Heading A short paragraph."]


def test_too_many_passages_are_refused(monkeypatch):
    monkeypatch.setattr(uploads, "MAX_PASSAGES", 1)
    with pytest.raises(DocumentError, match="limit"):
        build_passages([("a.txt", b"One."), ("b.txt", b"Two.")], words)
