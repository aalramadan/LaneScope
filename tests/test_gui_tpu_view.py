import copy
import json
import re
import shutil
from typing import Any

import pytest
from conftest import served
from test_gui_tpu_results import CHECK, RANKINGS, saved

from lanescope import demos

playwright = pytest.importorskip("playwright.sync_api")
expect = playwright.expect
MARKUP = "<img src=x onerror=\"document.title='owned'\"><b>bold</b>"


@pytest.fixture
def opened(browser):
    """Return a function that opens the page on paths and fails the test on a script error."""
    errors, contexts, servers = [], [], []

    def visit(*paths, address="", width=1440):
        server = served(paths)
        servers.append(server)
        url = f"http://localhost:{server.__enter__().server_address[1]}/"
        context = browser.new_context(viewport={"width": width, "height": 900})
        contexts.append(context)
        page = context.new_page()
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url + address)
        return page

    yield visit
    for context in contexts:
        context.close()
    for server in servers:
        server.__exit__(None, None, None)
    assert errors == []


@pytest.fixture
def results(tmp_path):
    """Return a folder with one result of each command."""
    saved(tmp_path, "check.json", CHECK)
    for name in ("suggest.json", "time.json"):
        shutil.copy(RANKINGS / name, tmp_path / name)
    return tmp_path


def test_a_folder_of_tpu_results_opens_on_the_check_with_its_facts(opened, results):
    page = opened(results)

    details = page.locator("#tpu-details")
    expect(page.locator("#tpu-title")).to_have_text("kernel.py:matmul")
    expect(details).to_contain_text("The cycles are estimates of the TPU compiler")
    expect(details).to_contain_text("320,042")
    expect(details).to_contain_text("VMEM: 0.75 MiB of the limit of 16.00 MiB (4.7%)")
    expect(details).to_contain_text("Such a value decides the branch at kernel.py:9")
    expect(details.locator(".tpu-source")).to_have_text("total += jnp.dot(x, y)")
    assert page.locator(".tpu-vmem > .meter span").evaluate("e => e.style.width") == "4.6875%"
    expect(page.locator("#traces-link")).to_be_hidden()
    expect(page.locator("#empty-state")).to_be_hidden()


def test_a_search_shows_its_ranking_its_best_setting_and_its_failures(opened, results):
    page = opened(results)
    page.locator(".tpu-file", has_text="suggest.json").click()

    rows = page.locator(".tpu-settings tbody tr")
    expect(rows).to_have_count(6)
    expect(rows.first).to_contain_text("bm=256 bk=512 bn=256")
    expect(rows.first.locator(".tpu-mark")).to_have_text("fewest cycles")
    expect(rows.nth(1)).to_contain_text("0.50x vs current")
    failed = page.locator(".tpu-failed li")
    expect(failed).to_contain_text("bm=1024 bk=1024 bn=1024 does not fit in the VMEM limit")
    assert page.url.endswith("#tpu=0%2Fsuggest.json")


def test_the_keyboard_keeps_its_place_in_the_list_of_results(opened, results):
    page = opened(results)
    page.locator(".tpu-file").nth(1).focus()
    page.keyboard.press("Enter")

    expect(page.locator(".tpu-file").nth(1)).to_have_attribute("aria-pressed", "true")
    expect(page.locator(".tpu-file").nth(1)).to_be_focused()


def test_a_timing_shows_the_median_beside_the_estimate_and_the_outputs(opened, tmp_path):
    for name in ("suggest.json", "time.json"):
        shutil.copy(RANKINGS / name, tmp_path / name)
    page = opened(tmp_path, address="#tpu=0%2Ftime.json")

    row = page.locator(".tpu-times tbody tr", has_text="bm=512 bk=1024 bn=256")
    expect(row).to_contain_text("150.0 µs")
    expect(row.locator("td").nth(2)).to_contain_text("500")
    expect(row.locator("td").nth(3)).to_contain_text("differs")
    expect(page.locator("#tpu-details")).to_contain_text("come from suggest.json")


def test_a_folder_of_both_kinds_keeps_its_start_page_and_links_each_view(opened, results):
    demos.transpose_trace().save(results / "transpose.npz")
    page = opened(results)

    expect(page.locator("figure.grid svg").first).to_be_visible()
    expect(page.locator("#tpu-view")).to_be_hidden()
    page.locator("#tpu-button").click()
    expect(page.locator("#tpu-view")).to_be_visible()
    expect(page.locator("#layout")).to_be_hidden()
    page.go_back()
    expect(page.locator("#layout")).to_be_visible()
    expect(page.locator("#tpu-view")).to_be_hidden()
    page.go_forward()
    page.locator("#traces-link").click()
    expect(page.locator("figure.grid svg").first).to_be_visible()


def test_the_summary_and_the_tpu_results_link_each_other(opened, results):
    demos.transpose_trace().save(results / "a.npz")
    demos.transpose_trace().save(results / "b.npz")
    page = opened(results)

    expect(page.locator("#summary-content")).to_be_visible()
    page.locator("#tpu-button").click()
    expect(page.locator("#summary-view")).to_be_hidden()
    expect(page.locator("#trace-select option:checked")).to_have_text("Choose a CUDA trace")
    page.locator("#traces-link").click()
    expect(page.locator("#summary-content")).to_be_visible()
    expect(page.locator("#tpu-view")).to_be_hidden()
    page.go_back()
    expect(page.locator("#tpu-view")).to_be_visible()


def with_markup(value: Any) -> Any:
    """Return a JSON value with markup in place of each of its texts and added to each key."""
    if isinstance(value, dict):
        return {key: with_markup(item) for key, item in value.items()}
    if isinstance(value, list):
        return [with_markup(item) for item in value]
    return MARKUP if isinstance(value, str) else value


def test_markup_in_any_text_of_a_result_stays_text(opened, tmp_path):
    check = with_markup(CHECK)
    check["current"] |= {"error": "", "params": {MARKUP: MARKUP}}
    check["current"]["kernels"][0]["lines"][0]["opcodes"] = {MARKUP: 1}
    saved(tmp_path, "check.json", check)
    search = copy.deepcopy(check)
    search["others"] = [copy.deepcopy(check["current"]) | {"error": MARKUP, "params": {MARKUP: 1}}]
    saved(tmp_path, "suggest.json", search)
    timing = with_markup(json.loads((RANKINGS / "time.json").read_text()))
    timing["settings"][0]["error"] = ""
    saved(tmp_path, "time.json", timing)
    (tmp_path / "<b>odd<b>.json").write_text("{")
    page = opened(tmp_path)

    for index in range(3):
        page.locator(".tpu-file").nth(index).click()
        expect(page.locator("#tpu-details")).to_contain_text("<b>bold</b>")
        assert page.locator("#tpu-view img, #tpu-view b").count() == 0
    expect(page.locator("#tpu-skipped")).to_contain_text("<b>odd<b>.json")
    assert page.title() != "owned"


def test_skipped_files_are_named_beside_the_results_and_on_an_empty_page(opened, results):
    alone = results / "alone"
    alone.mkdir()
    (alone / "broken.json").write_text("{")

    page = opened(results)
    expect(page.locator("#tpu-skipped")).to_contain_text("The page skipped alone/broken.json")
    empty = opened(alone)
    expect(empty.locator("#empty-state")).to_be_visible()
    expect(empty.locator("#empty-skipped")).to_contain_text("The page skipped broken.json")


@pytest.mark.parametrize("name", ["check.json", "suggest.json", "time.json"])
def test_a_phone_shows_each_result_without_scrolling_sideways(opened, results, name):
    page = opened(results, address=f"#tpu=0%2F{name}", width=390)

    expect(page.locator("#tpu-subtitle")).to_have_text(re.compile(re.escape(name)))
    assert page.evaluate("document.documentElement.scrollWidth") == 390


def test_the_summary_the_comparison_and_the_tpu_results_show_one_at_a_time(opened, results):
    for index, name in enumerate(("before", "after")):
        (results / name).mkdir()
        demos.transpose_trace(tiles_per_side=1 + index).save(results / name / "trace-0.npz")
    page = opened(results / "before", results / "after", results)
    views = {name: page.locator(f"#{name}-view") for name in ("summary", "comparison", "tpu")}

    def only(shown):
        for name, view in views.items():
            expect(view).to_be_visible(visible=name == shown)

    only("summary")
    page.locator("#compare-button").click()
    only("comparison")
    expect(page).to_have_url(re.compile("#before="))
    page.locator("#tpu-button").click()
    only("tpu")
    expect(page.locator("#tpu-button")).to_have_attribute("aria-pressed", "true")
    page.go_back()
    only("comparison")
    expect(page.locator("#tpu-button")).to_have_attribute("aria-pressed", "false")
    page.locator("#summary-button").click()
    only("summary")
    page.locator("#summary-lines tr").first.click()
    expect(page.locator("#layout")).to_be_visible()
    only(None)
