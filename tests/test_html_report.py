import dataclasses
import re
import time
from xml.etree import ElementTree

import numpy as np
import pytest

from lanescope import demos, html_report, trace_reports
from lanescope.trace import WARP_SIZE, Access, Kind, Space, Trace


def svgs(page):
    return re.findall(r"<svg xmlns=.*?</svg>", page, flags=re.S)


def test_table_lists_every_instruction():
    page = html_report.render_trace_report(demos.transpose_trace())
    table = page.split("<table>")[1].split("</table>")[0]
    assert table.count("<tr><td>") == 4


def test_only_instructions_above_their_ideal_get_a_grid():
    page = html_report.render_trace_report(demos.transpose_trace())
    assert re.findall(r'<section id="pc-([0-9a-f]+)-(\w+)"', page) == [("120", "shared")]


def test_column_conflict_fills_bank_0_with_the_darkest_step():
    page = html_report.render_trace_report(demos.transpose_trace())
    (grid,) = svgs(page)
    assert grid.count('class="cell d4"') == 32
    assert grid.count('class="cell') == 32


def test_every_grid_is_well_formed_svg():
    trace = demos.transpose_trace()
    accesses = [trace.access(row) for row in range(len(trace))]
    accesses.append(
        Access(0x400, Space.GLOBAL, Kind.LOAD, 4, tuple(8 * lane for lane in range(WARP_SIZE)))
    )
    for grid in svgs(
        html_report.render_trace_report(Trace.from_accesses(accesses, trace.metadata))
    ):
        ElementTree.fromstring(grid)


def test_source_text_is_escaped():
    trace = Trace.from_accesses(
        [Access(0x10, Space.SHARED, Kind.LOAD, 4, tuple(128 * lane for lane in range(WARP_SIZE)))],
        {"source": ["if (a < b && c > d) x = s[i];"], "lines": {"0x10": 1}},
    )
    page = html_report.render_trace_report(trace)
    assert "a &lt; b &amp;&amp; c &gt; d" in page
    assert "a < b" not in page


def test_fixes_name_the_sample_and_the_shared_accesses_above_the_buffer(monkeypatch):
    trace = demos.transpose_trace()
    searched = trace_reports.suggest

    def sampled(*arguments, **options):
        reach = {
            "counts_above": True,
            "screened": {"distinct": 9000, "sample": 4096, "counted": 48},
        }
        return searched(*arguments, **options) | reach

    monkeypatch.setattr(trace_reports, "suggest", sampled)
    page = html_report.render_trace_report(trace)
    assert "These counts take in the accesses of the shared arrays above the buffer" in page
    assert "on a sample of 4,096 accesses and counted the best 48 in full." in page


def test_trace_without_excess_says_so():
    trace = Trace.from_accesses(
        [Access(0x10, Space.SHARED, Kind.LOAD, 4, tuple(4 * lane for lane in range(WARP_SIZE)))]
    )
    assert "No instruction exceeds its ideal count." in html_report.render_trace_report(trace)


def test_instructions_past_the_limit_are_named():
    accesses = [
        Access(pc, Space.SHARED, Kind.LOAD, 4, tuple(128 * lane for lane in range(WARP_SIZE)))
        for pc in (0x10, 0x20, 0x30)
    ]
    page = html_report.render_trace_report(Trace.from_accesses(accesses), limit=1)
    assert len(re.findall(r'<section id="pc-', page)) == 1
    assert "2 more instructions exceed their ideal count." in page


@pytest.mark.parametrize("limit", [0, 1, 3])
def test_table_links_only_to_the_sections_it_draws(limit):
    accesses = [
        Access(pc, Space.SHARED, Kind.LOAD, 4, tuple(128 * lane for lane in range(WARP_SIZE)))
        for pc in (0x10, 0x20, 0x30)
    ]
    page = html_report.render_trace_report(Trace.from_accesses(accesses), limit=limit)
    links = re.findall(r'href="#([^"]+)"', page)
    sections = re.findall(r'<section id="([^"]+)"', page)
    assert sorted(links) == sorted(sections)
    assert len(sections) == limit


def test_report_of_a_recording_at_the_default_capacity_takes_seconds():
    trace = demos.transpose_trace()
    large = trace.select(np.resize(np.arange(len(trace)), 1 << 18))
    start = time.perf_counter()
    page = html_report.render_trace_report(large)
    # Moving and counting every row once per candidate change takes over a minute here.
    assert time.perf_counter() - start < 30
    assert "pad each 128-byte row by 4 bytes" in page


@pytest.mark.parametrize(
    ("degree", "step"), [(1, 0), (2, 1), (3, 2), (4, 2), (5, 3), (8, 3), (9, 4), (32, 4)]
)
def test_degree_class_bins_the_distinct_words_of_a_bank(degree, step):
    assert html_report.degree_class(degree) == step


def test_degree_outside_one_to_32_is_rejected():
    with pytest.raises(ValueError, match="1 to 32"):
        html_report.degree_class(0)


def test_negative_limit_is_rejected():
    with pytest.raises(ValueError, match="zero or more"):
        html_report.render_trace_report(demos.transpose_trace(), limit=-1)


def test_shared_sections_list_the_predicted_changes():
    page = html_report.render_trace_report(demos.transpose_trace())
    assert "XOR swizzle Swizzle&lt;5,2,5&gt; on byte offsets" in page
    assert "pad each 128-byte row by 4 bytes" in page


def test_suggestions_name_the_global_sectors_of_a_change_that_alters_them(monkeypatch):
    padding = {
        "change": "pad each 128-byte row by 16 bytes",
        "excessive_before": 896,
        "excessive_after": 208,
        "excessive_sectors_before": 0,
        "excessive_sectors_after": 256,
        "extra_bytes": 1024,
        "warps_lowered": None,
        "warps_with_excess": None,
        "launch": None,
        "split_accesses": None,
        "storage_order": None,
    }
    found = {
        "buffer": {"start": 0, "size": 8192},
        "data_dependent": False,
        "ranks_dependent": False,
        "found": 1,
        "changes": [padding],
        "untouched_tail": 0,
        "split_pcs": [],
        "counts_above": False,
        "wide_accesses": None,
        "screened": None,
    }
    assert "Excess sectors" not in html_report.render_trace_report(demos.matmul_tile_trace())
    monkeypatch.setattr(html_report.trace_reports, "suggest", lambda *args, **kwargs: found)
    page = html_report.render_trace_report(demos.matmul_tile_trace())
    assert "Excess sectors" in page
    assert "0 → 256" in page


def test_a_conflict_that_follows_the_input_values_says_that_fixes_may_help_less(tree_reads):
    page = html_report.render_trace_report(tree_reads)
    assert "may help less on other inputs" in page
    assert "lower in 16 of 16 warps" in page
    assert "No layout of the buffer removes them." not in page


def test_a_ranking_that_leaves_out_the_conflicts_that_follow_the_input_values_gives_no_caution():
    keys = np.random.default_rng(7).integers(0, 1024, (16, 8, WARP_SIZE))
    scatter = [
        Access(0x150, Space.SHARED, Kind.STORE, 4, tuple(4 * int(k) for k in keys[cta, w]), cta, w)
        for cta in range(16)
        for w in range(8)
    ]
    transpose = demos.transpose_trace()
    accesses = [*(transpose.access(row) for row in range(len(transpose))), *scatter]
    page = html_report.render_trace_report(Trace.from_accesses(accesses, transpose.metadata))
    assert "pad each 128-byte row by 4 bytes" in page
    assert "may help less on other inputs" not in page


def test_a_conflict_that_follows_the_input_values_without_a_fix_says_why():
    page = html_report.render_trace_report(demos.histogram_trace())
    assert "No layout of the buffer removes them." in page


def test_the_report_names_the_origin_under_the_source_line_of_an_inlined_instruction(
    inlined_transpose,
):
    metadata = inlined_transpose.metadata | {"origin_text": [{"3": "a < b && c"}]}
    page = html_report.render_trace_report(
        dataclasses.replace(inlined_transpose, metadata=metadata)
    )
    origin = "inlined from tile_copy.cuh:3: a &lt; b &amp;&amp; c"
    table = page.split("<table>")[1].split("</table>")[0]
    assert f'<br><span class="sub">{origin}</span>' in table
    section = page.split('<section id="pc-120-shared">')[1].split("</section>")[0]
    assert f'<p class="sub">{origin}</p>' in section
    assert page.count("inlined from") == 2


def test_suggestions_say_what_each_change_does_to_the_launch(crowded_transpose):
    page = html_report.render_trace_report(crowded_transpose)
    assert '<tr class="launch"><td colspan="4">Shared memory per block stays the same' in page
    assert (
        '<tr class="launch warn"><td colspan="4">Shared memory per block grows from at least '
        "16,000 to at least 16,128 bytes; the SM holds at most 5 blocks in place of 6.</td></tr>"
    ) in page


def test_suggestions_with_measured_launch_resources_say_the_exact_launch(crowded_transpose):
    resources = [{"block": [32, 8, 1], "static_shared_bytes": 16_000, "dynamic_shared_bytes": 0}]
    page = html_report.render_trace_report(crowded_transpose, launch_resources=resources)
    assert (
        '<tr class="launch warn"><td colspan="4">Shared memory per block grows from 16,000 to '
        "16,128 bytes; the SM holds 5 blocks in place of 6.</td></tr>"
    ) in page


def test_suggestions_name_the_accesses_that_a_change_needs_split(vector_filled_transpose):
    page = html_report.render_trace_report(vector_filled_transpose)
    assert (
        '<tr class="split"><td colspan="4">The change breaks the alignment of the wide accesses '
        "of pc 0x10, which the compiler then issues as narrower ones, therefore its counts "
        "assume 4-byte accesses.</td></tr>"
    ) in page


def test_suggestions_of_a_trace_without_device_facts_have_no_launch_rows():
    assert 'class="launch' not in html_report.render_trace_report(demos.transpose_trace())


def test_table_marks_estimated_counts_with_one_footnote_per_kind(zero_fill_copy):
    page = html_report.render_trace_report(zero_fill_copy)
    assert page.count('<p class="sub">+ Estimated: some lanes of a cp.async copy') == 1
    assert "~ Estimated" not in page
    assert re.search(r"0x0040</a> \+</td>", page)


def test_table_marks_the_instructions_whose_conflicts_follow_the_input_values():
    page = html_report.render_trace_report(demos.histogram_trace())
    assert re.search(r"0x0170</a> \*</td>", page)
    assert page.count('<p class="sub">* The conflicts of this instruction follow the values') == 1
    assert "* The conflicts" not in html_report.render_trace_report(demos.transpose_trace())


def test_the_report_shows_the_readable_name_of_a_mangled_kernel():
    trace = demos.transpose_trace()
    mangled = {"kernel": "_Z9transposeIfEvPT_"}
    page = html_report.render_trace_report(
        dataclasses.replace(trace, metadata=trace.metadata | mangled)
    )
    assert "<title>LaneScope report of transpose&lt;float&gt;</title>" in page
    assert '<h1 title="void transpose&lt;float&gt;(float*)">transpose&lt;float&gt;</h1>' in page


def test_the_excess_and_the_bank_conflicts_stay_in_view_at_a_width_of_1200_pixels(browser):
    trace = demos.transpose_trace()
    source = list(trace.metadata["source"])
    # A source line as long as those of a CUTLASS kernel widens the table past the page.
    source[9] = (
        "    out[(y + j) * n + x] = alpha * tile[threadIdx.x][threadIdx.y + j] + beta * c[k];"
    )
    trace = dataclasses.replace(trace, metadata=trace.metadata | {"source": source})
    page = browser.new_page(viewport={"width": 1200, "height": 800})
    page.set_content(html_report.render_trace_report(trace))
    view = page.locator(".scroll").first.bounding_box()
    assert view is not None
    for name in ("Excessive", "Bank conflicts"):
        cell = page.locator(".scroll th", has_text=name).first.bounding_box()
        assert cell is not None and cell["x"] + cell["width"] <= view["x"] + view["width"], name
    page.close()


def test_suggestions_name_the_line_that_keeps_its_storage_order(coarse_bin_mask, monkeypatch):
    found = trace_reports.suggest

    def kept_first(*args, **kwargs):
        data = found(*args, **kwargs | {"limit": 50})
        return data | {"changes": [item for item in data["changes"] if item["storage_order"]]}

    monkeypatch.setattr(html_report.trace_reports, "suggest", kept_first)
    page = html_report.render_trace_report(coarse_bin_mask)
    assert "Line 29 of bitmask.cuh (pcs 0x930 and 0x1110) keeps its index" in page
