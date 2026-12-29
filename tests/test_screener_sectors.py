from signals import universe


class _Resp:
    def __init__(self, code, text=""):
        self.status_code, self.text = code, text


class _Session:
    def __init__(self, pages):
        self.pages, self.calls = pages, []

    def get(self, url, headers=None, timeout=None):
        self.calls.append(url)
        return self.pages.get(url, _Resp(404))


def test_the_sector_comes_from_the_company_pages_nse_classification_and_is_looked_up_once_per_code():
    b = universe.SCREENER_BASE
    page = lambda code: _Resp(200, f'<p class="sub"><a href="/market/{code}/IN060101/" title="Broad Industry">Pharma</a></p>')     # noqa: E731
    s = _Session({f"{b}/company/AAA/": page("IN06/IN0601"), f"{b}/company/BBB/": page("IN06/IN0601"), f"{b}/company/OIL/": page("IN02/IN0201"),
                  f"{b}/market/IN06/IN0601/": _Resp(200, '<h1 class="margin-0">Healthcare Companies</h1>'),
                  f"{b}/market/IN02/IN0201/": _Resp(200, '<h1 class="margin-0">Oil, Gas &amp; Consumable Fuels Companies</h1>')})
    got = universe.fetch_screener_sectors(["AAA", "BBB", "OIL", "NONE"], pause=0, session=s)
    assert got == {"AAA": "Healthcare", "BBB": "Healthcare", "OIL": "Oil Gas & Consumable Fuels"}                          # NSE's spelling, unknown stock left out
    assert s.calls.count(f"{b}/market/IN06/IN0601/") == 1


def test_a_rate_limit_stops_the_lookups_and_keeps_what_was_found():
    b = universe.SCREENER_BASE
    s = _Session({f"{b}/company/AAA/": _Resp(200, '<a href="/market/IN06/IN0601/IN060101/">x</a>'), f"{b}/market/IN06/IN0601/": _Resp(200, "<h1>Healthcare Companies</h1>"),
                  f"{b}/company/BBB/": _Resp(429)})
    assert universe.fetch_screener_sectors(["AAA", "BBB", "CCC"], pause=0, session=s) == {"AAA": "Healthcare"} and f"{b}/company/CCC/" not in s.calls
