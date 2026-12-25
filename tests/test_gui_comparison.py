import json
import re
import time
import urllib.error
import urllib.request

import pytest
from conftest import padded_transpose

from lanescope import demos

playwright = pytest.importorskip("playwright.sync_api")
expect = playwright.expect


@pytest.fixture(scope="module")
def comparison_url(tmp_path_factory, serve):
    """Return the address of a server with a recording before a fix and one after it."""
    folder = tmp_path_factory.mktemp("pair")
    rounds = {"before": [1_600_000, 1_700_000, 1_650_000], "after": [410_000, 420_000, 400_000]}
    for name, first in (("before", demos.transpose_trace()), ("after", padded_transpose())):
        (folder / name).mkdir()
        first.save(folder / name / "trace-0.npz")
        demos.histogram_trace().save(folder / name / "trace-1.npz")
        times = {"launches": [1] * 3, "nanoseconds": rounds[name], "shortest": 1, "longest": 1}
        result = {"format": 1, "rounds": 3, "kernels": {"transpose": times}}
        (folder / name / "kernel-times.json").write_text(json.dumps(result))
    with serve([folder / "before", folder / "after"]) as server:
        yield f"http://localhost:{server.server_address[1]}/"


def opened(browser, url, width=1280):
    context = browser.new_context(viewport={"width": width, "height": 900})
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(url)
    return page, errors


@pytest.fixture
def start_page(browser, comparison_url):
    """Return the start page of the two recordings, and fail on any error of its scripts."""
    page, errors = opened(browser, comparison_url)
    page.wait_for_selector("#summary-lines tr")
    yield page
    page.context.close()
    assert errors == []


def test_the_comparison_route_answers_and_names_a_bad_id(comparison_url):
    deadline = time.monotonic() + 60
    while True:
        with urllib.request.urlopen(f"{comparison_url}api/comparison?before=0&after=1") as found:
            answer = json.loads(found.read())
        if answer["state"] == "done":
            break
        assert time.monotonic() < deadline
        time.sleep(0.02)
    assert (answer["before"], answer["after"]) == ("0", "1")
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(f"{comparison_url}api/comparison?before=0&after=9")
    assert error.value.code == 400


def test_the_start_page_shows_the_total_of_each_recording_in_place_of_one_sum(start_page):
    rows = start_page.locator("#recording-rows tr")
    expect(rows).to_have_count(2)
    expect(rows.nth(0)).to_contain_text(re.compile(r"4,133.*before"))
    expect(rows.nth(1)).to_contain_text(re.compile(r"165.*after"))
    expect(start_page.locator("#summary-stats")).not_to_contain_text("Extra")
    start_page.locator('input[name="summary-unit"][value="sectors"]').check(force=True)
    expect(rows.nth(0)).not_to_contain_text("4,133")


def test_the_comparison_shows_totals_changes_and_the_verdict_on_the_times(start_page):
    start_page.locator("#compare-button").click()
    totals = start_page.locator("#comparison-totals")
    expect(totals).to_contain_text("4,133")
    expect(totals).to_contain_text("165")
    expect(totals).to_contain_text("−3,968 (−96%)")
    expect(start_page.locator("#comparison-verdict")).to_contain_text("a speedup of 4.02x")
    kernel = start_page.locator("#comparison-kernels tr").first
    expect(kernel).to_contain_text("transpose")
    expect(kernel.locator("td").nth(3)).to_have_text("−3,968 (−100%)")
    expect(kernel.locator("td").nth(6)).to_have_text("4.02x")
    line = start_page.locator("#comparison-lines tr").first
    expect(line.locator("td").nth(3)).to_have_text("−3,968 (−100%)")
    expect(start_page.locator("#trace-select option:checked")).to_have_text(
        "Comparison of two recordings"
    )
    start_page.locator('input[name="comparison-unit"][value="sectors"]').check(force=True)
    expect(start_page.locator("#comparison-kernels-title")).to_have_text("Extra sectors by kernel")


def test_each_count_opens_the_launch_of_its_side_and_back_returns_to_the_pair(start_page):
    start_page.locator("#compare-button").click()
    counts = start_page.locator("#comparison-kernels tr").first.locator("a")
    for index, trace in enumerate(("0/trace-0.npz", "1/trace-0.npz")):
        counts.nth(index).click()
        start_page.wait_for_selector("figure.grid svg")
        expect(start_page.locator("#comparison-view")).to_be_hidden()
        assert start_page.locator("#trace-select").input_value() == trace
        selected = start_page.locator('#instruction-rows tr[aria-selected="true"]')
        expect(selected).to_have_attribute("data-key", "0x120/shared")
        start_page.go_back()
        expect(start_page.locator("#comparison-view")).to_be_visible()
        assert start_page.evaluate("location.hash") == "#before=0&after=1"
    start_page.go_back()
    expect(start_page.locator("#summary-view")).to_be_visible()
    expect(start_page.locator("#comparison-view")).to_be_hidden()


def test_a_trace_picked_on_the_comparison_returns_to_it_with_back(start_page):
    start_page.locator("#compare-button").click()
    expect(start_page.locator("#comparison-kernels tr")).to_have_count(2)
    start_page.select_option("#trace-select", "0/trace-1.npz")
    start_page.wait_for_selector("figure.grid svg")
    start_page.go_back()
    expect(start_page.locator("#comparison-view")).to_be_visible()


def test_the_address_opens_its_pair_and_follows_the_pickers(browser, comparison_url):
    page, errors = opened(browser, f"{comparison_url}#before=1&after=0")
    totals = page.locator("#comparison-totals")
    expect(totals).to_contain_text("+3,968")
    expect(page.locator("#comparison-before")).to_have_value("1")
    page.locator("#comparison-swap").click()
    expect(totals).to_contain_text("−3,968")
    assert page.evaluate("location.hash") == "#before=0&after=1"
    page.select_option("#comparison-after", "0")
    expect(page.locator("#comparison-notes")).to_contain_text("name the same recording")
    assert page.evaluate("location.hash") == "#before=0&after=0"
    page.reload()
    expect(page.locator("#comparison-notes")).to_contain_text("name the same recording")
    page.context.close()
    assert errors == []


def test_an_address_of_a_pair_that_is_gone_says_so_on_the_start_page(browser, comparison_url):
    page, errors = opened(browser, f"{comparison_url}#before=0&after=8")
    expect(page.locator("#banner")).to_contain_text("no recording of this page has the id 8")
    expect(page.locator("#summary-view")).to_be_visible()
    page.context.close()
    assert errors == []


def test_the_start_page_and_the_comparison_fit_a_phone(browser, comparison_url):
    page, errors = opened(browser, comparison_url, width=390)
    page.wait_for_selector("#recording-rows tr")
    assert page.evaluate("document.documentElement.scrollWidth") <= 390
    page.locator("#compare-button").click()
    kernel = page.locator("#comparison-kernels tr").first
    expect(kernel).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth") <= 390
    for cell in kernel.locator("td").all():
        box = cell.bounding_box()
        assert box is not None and box["width"] >= 96 and box["x"] + box["width"] <= 390
    page.context.close()
    assert errors == []


def test_a_page_of_one_recording_offers_no_comparison(browser, tmp_path, serve):
    demos.transpose_trace().save(tmp_path / "trace-0.npz")
    demos.histogram_trace().save(tmp_path / "trace-1.npz")
    with serve([tmp_path]) as server:
        page, errors = opened(browser, f"http://localhost:{server.server_address[1]}/")
        page.wait_for_selector("#summary-lines tr")
        expect(page.locator("#recordings")).to_be_hidden()
        expect(page.locator("#summary-stats")).to_contain_text("Extra passes")
        page.context.close()
    assert errors == []
