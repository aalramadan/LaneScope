import functools
import http.server
import json
import pathlib
import runpy
import threading

import pytest

from lanescope.gui.browser import BrowserApi

ROOT = pathlib.Path(__file__).parent.parent


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    return BrowserApi(str(tmp_path_factory.mktemp("browser") / "demo"))


def ask(api, method, path, payload):
    return json.loads(api.request(method, path, json.dumps(payload)))


def test_browser_api_lists_the_demo_traces_and_the_llama_cpp_recordings(api):
    answer = ask(api, "GET", "/api/traces", {})
    assert answer["status"] == 200
    names = [trace["name"] for trace in answer["data"]["traces"]]
    assert names == [
        "1_transpose.npz",
        "2_row_sums.npz",
        "3_column_sums.npz",
        "4_matmul_tile.npz",
        "5_histogram.npz",
        "6_llama_cpp_indexer.npz",
        "7_llama_cpp_indexer_fixed.npz",
        "8_nvforest_infer.npz",
        "9_nvforest_infer_fixed.npz",
    ]


def test_browser_api_shows_the_shipped_tpu_check_with_its_source_lines(api):
    answer = ask(api, "GET", "/api/tpu", {})
    assert answer["status"] == 200
    [result] = answer["data"]["results"]
    assert (result["kind"], result["target"]) == ("check", "examples/tpu_matmul.py:kernel")
    [kernel] = result["kernels"]
    assert kernel["cycles"] == 320_042
    assert kernel["lines"][0]["place"] == "examples/tpu_matmul.py:14"
    assert "jnp.dot(x_ref[...], y_ref[...]" in kernel["lines"][0]["text"]
    assert answer["data"]["skipped"] == []


def test_browser_api_answers_the_overview_and_the_whatif_of_a_trace(api):
    listing = ask(api, "GET", "/api/traces", {})["data"]["traces"]
    transpose = next(trace["id"] for trace in listing if trace["name"] == "1_transpose.npz")
    overview = ask(api, "GET", "/api/trace", {"id": transpose})["data"]
    assert overview["totals"]["wavefronts"]["excessive"] == 3968
    change = {"kind": "swizzle", "bits": 5, "base": 2, "shift": 5}
    body = {"id": transpose, "buffer": {"start": 0, "size": 4096}, "change": change}
    whatif = ask(api, "POST", "/api/whatif", body)
    assert whatif["status"] == 200
    assert whatif["data"]["totals"]["wavefronts"]["excessive"] == {"before": 3968, "after": 0}


@pytest.mark.parametrize(
    ("method", "path", "payload", "status"),
    [
        ("GET", "/api/none", {}, 404),
        ("GET", "/api/trace", {"id": "9/none.npz"}, 404),
        ("GET", "/api/trace", [], 400),
        ("POST", "/api/whatif", [], 400),
    ],
)
def test_browser_api_answers_a_bad_request_with_its_status(api, method, path, payload, status):
    answer = ask(api, method, path, payload)
    assert answer["status"] == status
    assert answer["error"]


def test_built_page_runs_the_api_in_the_browser_with_relative_paths(tmp_path):
    # Running the file leaves no bytecode in scripts/, unlike an import.
    build_site = runpy.run_path(str(ROOT / "scripts" / "build_site.py"))
    build_site["assemble"](tmp_path, "lanescope-1.0.0-py3-none-any.whl")
    page = (tmp_path / "index.html").read_text()
    assert '<meta name="lanescope-backend" content="pyodide" />' in page
    assert 'content="./lanescope-1.0.0-py3-none-any.whl"' in page
    assert 'id="pyodide-status"' in page
    assert "/static/" not in page
    assert all((tmp_path / name).is_file() for name in build_site["ASSETS"] + (".nojekyll",))


def test_built_page_holds_every_module_that_the_page_imports(tmp_path, page_modules):
    build_site = runpy.run_path(str(ROOT / "scripts" / "build_site.py"))
    build_site["assemble"](tmp_path, "lanescope-1.0.0-py3-none-any.whl")
    assert [name for name in page_modules if not (tmp_path / name).is_file()] == []


def test_browser_api_sums_the_demo_in_one_call_without_threads(api):
    answer = ask(api, "GET", "/api/summary", {})
    assert answer["status"] == 200
    data = answer["data"]
    assert data["state"] == "done"
    assert data["traces"] == 9
    runs = {line["run"] for line in data["lines"]}
    assert "demo/5_histogram.npz" in runs
    histogram = next(line for line in data["lines"] if line["run"] == "demo/5_histogram.npz")
    assert histogram["data_dependent"] is True


def test_browser_api_compares_the_llama_cpp_kernel_with_its_fix_first(api):
    data = ask(api, "GET", "/api/comparison", {})["data"]
    assert (data["before"], data["after"]) == (
        "0/6_llama_cpp_indexer.npz",
        "0/7_llama_cpp_indexer_fixed.npz",
    )
    assert data["comparison"]["total"]["after"]["wavefronts"]["excessive"] == 0


def test_built_page_that_cannot_load_python_says_so_in_place_of_loading(tmp_path, browser):
    build_site = runpy.run_path(str(ROOT / "scripts" / "build_site.py"))
    build_site["assemble"](tmp_path, "lanescope-1.0.0-py3-none-any.whl")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_path))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    try:
        page = browser.new_page()
        page.route("https://cdn.jsdelivr.net/**", lambda route: route.abort())
        page.goto(f"http://127.0.0.1:{server.server_address[1]}/")
        banner = page.locator("#banner")
        banner.wait_for(state="visible")
        assert "cdn.jsdelivr.net" in banner.inner_text()
        assert "reload" in banner.inner_text()
        assert page.locator("#pyodide-status").count() == 0
        page.close()
    finally:
        server.shutdown()
        server.server_close()
