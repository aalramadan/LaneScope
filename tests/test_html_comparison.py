import pathlib
import re

import pytest

from lanescope import (
    comparison_text,
    demos,
    html_comparison,
    line_changes,
    recording_comparison,
    summary,
)
from lanescope.fixes import layouts

PATHS = (pathlib.Path("before"), pathlib.Path("after"))


def side(*traces, kernel=None, rounds=None):
    names = []
    items = []
    for index, trace in enumerate(traces):
        if kernel is not None:
            trace.metadata["kernel"] = kernel
        names.append(trace.metadata["kernel"])
        items.append((f"trace-{index}.npz", "run", summary.trace_facts(trace)))
    if rounds is None:
        return summary.summarize(items, every_line=True)
    kernels = {
        name: {"launches": [1] * len(rounds), "nanoseconds": rounds, "shortest": 1, "longest": 1}
        for name in names
    }
    times = {"run": {"format": 1, "rounds": len(rounds), "kernels": kernels}}
    return summary.summarize(items, times=times, every_line=True)


def padded_transpose():
    """Return the transpose with each row of its tile padded by one float, free of conflicts."""
    trace = demos.transpose_trace()
    return layouts.apply_layout_change(trace, layouts.infer_buffer(trace), layouts.Padding(128, 4))


def render(before, after, unit="wavefronts", limit=10, notes=()):
    data = recording_comparison.compare_summaries(before, after)
    view = comparison_text.comparison_view(data, *PATHS, unit, limit)
    lines = line_changes.compare_lines(before, after)
    return html_comparison.render_comparison_page(data, lines, view, notes, unit, limit)


def section(page, title):
    return page.split(f"<h2>{title}</h2>")[1].split("<h2>")[0]


def test_the_page_shows_the_totals_and_draws_a_bar_per_kernel_and_line():
    page = render(side(demos.transpose_trace()), side(padded_transpose()))
    totals = section(page, "Extra passes of the whole run")
    assert re.findall(r'class="num total">([\d,]+)<', totals) == ["3,968", "0"]
    assert re.findall(r"width:([\d.]+)%", totals) == ["100.0", "0.0"]
    assert "−3,968 (−100%)" in totals
    kernels = section(page, "Extra passes by kernel")
    assert re.findall(r"width:([\d.]+)%", kernels) == ["100.0", "0.0"]
    lines = section(page, "Lines whose extra passes changed most")
    assert "transpose</code>" in lines and "−3,968 (−100%)" in lines


def test_the_page_holds_everything_it_shows():
    page = render(side(demos.transpose_trace()), side(padded_transpose()))
    assert not re.search(r"<(script|link|img)|https?://|url\(", page)


def test_the_page_gives_the_verdict_on_the_times():
    before = side(demos.transpose_trace(), rounds=[1_600_000, 1_700_000, 1_650_000])
    after = side(padded_transpose(), rounds=[410_000, 420_000, 400_000])
    page = render(before, after)
    assert "1.65 ms before and 410 us after, a speedup of 4.02x." in page
    assert '<td class="num">4.02x</td>' in section(page, "Kernel time by kernel")


def test_names_and_notes_are_escaped():
    first, second = (side(demos.transpose_trace(), kernel="f<int>&") for _ in range(2))
    page = render(first, second, notes=["ran <b>alone</b>"])
    assert "f&lt;int&gt;&amp;" in page and "f<int>" not in page
    assert "<li>ran &lt;b&gt;alone&lt;/b&gt;</li>" in page


def test_equal_sides_say_that_no_line_changed():
    data = side(demos.transpose_trace())
    page = render(data, data)
    assert "No line changed its extra passes." in page
    assert "Change: none" in page


def test_the_limit_counts_the_lines_that_it_leaves_out():
    traces = [demos.transpose_trace(), demos.histogram_trace()]
    clean = [padded_transpose(), demos.histogram_trace()]
    clean[1] = layouts.apply_layout_change(
        clean[1], layouts.infer_buffer(clean[1]), layouts.Padding(128, 4)
    )
    page = render(side(*traces), side(*clean), limit=1)
    assert "and 1 more kernel" in section(page, "Extra passes by kernel")
    assert section(page, "Lines whose extra passes changed most").count("<tr><td>") == 1


@pytest.mark.parametrize(
    ("before", "after", "text"),
    [
        (100, 100, "none"),
        (0, 5, "+5"),
        (1000, 1, "−999 (−99%)"),
        (1000, 999, "−1 (−&lt;1%)"),
        (4, 6, "+2 (+50%)"),
    ],
)
def test_a_change_names_its_size_and_never_rounds_to_a_whole_fix(before, after, text):
    shown = re.sub(r"</?span[^>]*>", "", html_comparison.change_text(before, after))
    assert shown == text


def test_the_page_fits_a_phone(browser):
    page = browser.new_page(viewport={"width": 390, "height": 844})
    page.set_content(render(side(demos.transpose_trace()), side(padded_transpose())))
    assert page.evaluate("document.documentElement.scrollWidth") <= 390
    page.close()
