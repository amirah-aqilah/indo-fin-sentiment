from indofin.scrape import parse_index_page

HTML = """
<html><body>
<article>
  <a href="https://www.cnbcindonesia.com/market/20261208061537-17-791843/meski-ihsg-merah-investor-asing-malah-borong-10-saham-ini">
    <img src="x.jpg" alt="foto">
  </a>
  <a href="https://www.cnbcindonesia.com/market/20261208061537-17-791843/meski-ihsg-merah-investor-asing-malah-borong-10-saham-ini">
    <h2>Meski IHSG Merah, Investor Asing Malah Borong 10 Saham Ini</h2>
  </a>
</article>
<article>
  <a href="https://www.cnbcindonesia.com/market/20261208060931-17-791842/duit-asing-keluar?utm=1">
    <h2 class="title">  Duit Asing Keluar Rp71,24 M, Saham Bank-Tambang
      Banyak Dilepas </h2>
  </a>
</article>
<a href="https://www.cnbcindonesia.com/news/20261208060931-4-1/not-market">Bukan berita market sama sekali</a>
<a href="/market/indeks/5?page=2">2</a>
</body></html>
"""


def test_parse_index_page():
    rows = parse_index_page(HTML)
    assert len(rows) == 2
    by_id = {r["article_id"]: r for r in rows}
    assert by_id["791843"]["headline"] == "Meski IHSG Merah, Investor Asing Malah Borong 10 Saham Ini"
    assert by_id["791843"]["published"] == "2026-12-08T06:15:37"
    assert by_id["791842"]["headline"] == "Duit Asing Keluar Rp71,24 M, Saham Bank-Tambang Banyak Dilepas"
    assert "utm" not in by_id["791842"]["url"]
