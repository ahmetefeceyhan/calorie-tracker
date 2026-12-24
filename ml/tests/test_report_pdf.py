"""Rapor birleştirici: bağlantı çevirisi ve sahiplik satırı (PDF basımı Chrome ister, testte yok)."""

import pytest

from kalori.report.build_pdf import GITHUB, chapter_files, rewrite_links, strip_owner


def test_chapter_links_become_anchors_and_repo_links_go_to_github():
    chapters = {"05-m2-geometri.md": "ch-05-m2-geometri"}
    md = "[rapor 05](05-m2-geometri.md), [lisans](../LISANSLAR.md), [x](https://a.b), ![](fig/03-mimari.png)"
    out = rewrite_links(md, chapters)
    assert "[rapor 05](#ch-05-m2-geometri)" in out
    assert f"[lisans]({GITHUB}docs/LISANSLAR.md)" in out
    assert "[x](https://a.b)" in out
    assert "![](fig/03-mimari.png)" in out


def test_owner_line_is_stripped():
    assert strip_owner("# Giriş\n\n_Sahibi: Rol C_\n\nMetin") == "# Giriş\n\nMetin"


def test_every_chapter_renders_and_internal_links_resolve():
    pytest.importorskip("markdown_it")
    from kalori.report.build_pdf import anchor, render

    files = chapter_files()
    assert len(files) == 12
    out = render(files)
    for p in files:
        assert f'id="{anchor(p)}"' in out
    assert "Sahibi:" not in out
    assert ".md)" not in out
