"""Price action: favorite setup types (a filter that keeps only the starred ones) and previous / next stepping through the charts of the current list."""
from pathlib import Path

HTML = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text()


def test_favorites_are_starred_in_a_box_next_to_the_setup_filter_and_filter_the_list_and_the_backtest():
    for needle in ('id="paFavBox"', 'id="paFavOnly"', "function renderFavs()", '"paFavs", "paFavOnly"', "paFavs: state.paFavs, paFavOnly: state.paFavOnly",
                   "(!state.paFavOnly || state.paFavs[s.kind])", "(!state.paFavOnly || state.paFavs[r.kind])", '["paFo", "checked"], ["paFavOnly", "checked"]'):
        assert needle in HTML, needle


def test_a_setup_chart_has_previous_and_next_buttons_and_arrow_keys_over_the_filtered_list():
    for needle in ('id: "paPrev"', 'id: "paNext"', "function paStep(d, focusId)", "function paNeighbours()", "arrow keys also step", "if (state.paSel && (e.key === \"ArrowLeft\""):
        assert needle in HTML, needle
