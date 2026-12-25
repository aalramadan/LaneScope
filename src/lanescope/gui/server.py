import collections
import contextlib
import dataclasses
import errno
import http.server
import json
import pathlib
import re
import signal
import socket
import sys
import threading
import traceback
import urllib.parse
import webbrowser
from collections.abc import Callable, Sequence
from typing import TypeVar

import numpy as np

from lanescope import __version__, kernel_names, kernel_times, summary, summary_text, trace_reports
from lanescope.fixes import codegen, ranking
from lanescope.fixes.layouts import Buffer, infer_buffer, lanes_inside
from lanescope.gui import recording_pairs, tpu_results
from lanescope.nsight import validate
from lanescope.text_view import plural, printable
from lanescope.trace import Space, Trace, read_metadata

STATIC = pathlib.Path(__file__).parent
STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
}
STATIC_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*\.(html|js|css|svg)")
DEFAULT_PORT = 8765
MAX_LISTED = 500
MAX_CACHED = 8
MAX_BODY = 1 << 16
SUGGESTIONS = 8
SHOWN_SKIPPED = 5
# The shared memory of current GPUs holds at most 228 KB per CTA, so a buffer that
# ends above 1 MiB is a typing error, and its search would run for hours.
MAX_BUFFER_END = 1 << 20
# Compute capabilities 9.0 and 10.0 give a block up to 227 KB of shared memory, the most of any GPU.
MAX_BLOCK_SHARED = 227 * 1024
WILDCARD_HOSTS = frozenset({"", "0.0.0.0", "::"})
STOP_SIGNALS = tuple(
    getattr(signal, name) for name in ("SIGTERM", "SIGHUP") if hasattr(signal, name)
)
MEASURED_QUANTITY = {"wavefronts": "shared_wavefronts", "sectors": "global_sectors"}
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
Field = TypeVar("Field", str, int, dict)
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' data:; base-uri 'none'; "
        "form-action 'none'; frame-ancestors 'none'"
    ),
}


class NotFound(LookupError):
    """A request names a route or a trace that does not exist."""


@dataclasses.dataclass(frozen=True)
class Listed:
    """One trace file found under the paths of the server."""

    id: str
    path: pathlib.Path
    name: str
    folder: str


@dataclasses.dataclass(frozen=True)
class LoadedTrace:
    """A trace in memory with its overview and the fix searches that the page asked for."""

    trace: Trace
    overview: dict
    # The launch configurations that lanescope time measured for the kernel of the trace.
    launch_resources: Sequence[dict] = ()
    searches: dict[tuple[Buffer | None, int | None], dict] = dataclasses.field(default_factory=dict)
    # The ranking of each buffer, which the instructions on one buffer share.
    rankings: ranking.SearchCache = dataclasses.field(default_factory=ranking.SearchCache)

    def suggest(self, buffer: Buffer | None, pc: int | None) -> dict:
        """Return the ranked fixes of a buffer or of the buffer that an instruction suggests."""
        key = (buffer, pc)
        if key not in self.searches:
            self.searches[key] = trace_reports.suggest(
                self.trace,
                buffer,
                pc,
                SUGGESTIONS,
                launch_resources=self.launch_resources,
                searches=self.rankings,
            )
        return self.searches[key]


@dataclasses.dataclass(frozen=True)
class SummaryFile:
    """One trace file of a summary, with its run and the stamp that its facts belong to."""

    id: str
    path: pathlib.Path
    run: str
    stamp: tuple[str, int, int]


@dataclasses.dataclass(frozen=True)
class Progress:
    """How many trace files the summary has read, which the page shows while it waits."""

    done: int
    total: int
    state: str = "summing"


class Library:
    """The trace files under the given paths, with the most recently used traces in memory.

    The summary of every trace reads each file once. A server reads them in a thread of
    its own and answers with the progress meanwhile, while a library without threads, as
    in the browser, reads them during the call. The lanescope command also lets the
    thread read many files in several processes.
    """

    def __init__(
        self, paths: Sequence[pathlib.Path], background: bool = True, processes: bool = False
    ) -> None:
        self.roots = [path.resolve() for path in paths]
        self._listed: dict[str, Listed] = {}
        self._cache: collections.OrderedDict[tuple, LoadedTrace] = collections.OrderedDict()
        self._file_facts: dict[pathlib.Path, tuple[tuple[int, int], dict]] = {}
        self._checks: dict[pathlib.Path, tuple[tuple, validate.CheckRows | None]] = {}
        self._lock = threading.Lock()
        self._background = background
        self._processes = processes
        self._facts: dict[tuple[str, int, int], summary.TraceFacts | None] = {}
        self._summing: threading.Thread | None = None
        self._closed = threading.Event()

    def listing(self) -> dict:
        """Return the trace files under the roots, at most MAX_LISTED shared fairly among them.

        Each root gets an equal part of the cap, and the part that a small root leaves goes
        to the others. `cut` names each folder whose list stops early, with the files listed.
        The facts of each file stay in memory until its size or its change time moves.
        """
        bases = [_base(root) for root in self.roots]
        labels = _root_labels(bases)
        candidates = [_trace_files(root) for root in self.roots]
        shares = _fair_shares([len(paths) for paths in candidates], MAX_LISTED)
        found: dict[str, tuple[Listed, dict]] = {}
        cut = []
        seen: set[pathlib.Path] = set()
        for index, (base, label, paths, share) in enumerate(
            zip(bases, labels, candidates, shares, strict=True)
        ):
            if share < len(paths):
                cut.append({"folder": label, "listed": share})
            for path in paths[:share]:
                seen.add(path)
                facts = self._listed_facts(path)
                if facts is None:
                    continue
                relative = path.relative_to(base).as_posix()
                item = Listed(f"{index}/{relative}", path, path.name, _folder(label, base, path))
                found[item.id] = (item, facts)
        with self._lock:
            self._listed = {key: item for key, (item, _) in found.items()}
            for path in [path for path in self._file_facts if path not in seen]:
                del self._file_facts[path]
        kernels = [facts["kernel"] for _, facts in found.values() if facts["kernel"]]
        names = kernel_names.readable(kernels)
        traces = []
        for item, facts in found.values():
            kernel = facts["kernel"]
            short = kernel_names.short_name(names[kernel]) if kernel else None
            traces.append(
                {"id": item.id, "name": item.name, "folder": item.folder}
                | facts
                | {"kernel_name": short}
            )
        return {"traces": traces, "truncated": bool(cut), "cut": cut}

    def tpu_results(self) -> dict:
        """Return the results of lanescope tpu under the roots, and the JSON files left out."""
        return tpu_results.listing(self.roots, _root_labels([_base(root) for root in self.roots]))

    def _check_rows(self, summary_file: pathlib.Path | None) -> validate.CheckRows | None:
        """Return the rows of a GPU check, read again only when its summary or its traces change."""
        if summary_file is None:
            return None
        key = (_stamp(summary_file), _stamp(summary_file.parent / "record"))
        with self._lock:
            known = self._checks.get(summary_file)
        if known is not None and known[0] == key:
            return known[1]
        rows = validate.read_check_rows(summary_file)
        with self._lock:
            self._checks[summary_file] = (key, rows)
        return rows

    def _listed_facts(self, path: pathlib.Path) -> dict | None:
        """Return the facts of a listed file, read again only when the file changed."""
        try:
            stat = path.stat()
        except FileNotFoundError:
            return None
        stamp = (stat.st_mtime_ns, stat.st_size)
        with self._lock:
            known = self._file_facts.get(path)
        if known is not None and known[0] == stamp:
            return known[1]
        facts = _file_facts(path)
        if facts is not None:
            with self._lock:
                self._file_facts[path] = (stamp, facts)
        return facts

    def summary(self) -> dict:
        """Return the summary of every trace under the roots, or its progress while it runs."""
        files = self._summed_files()
        facts = self._facts_or_progress(files)
        if isinstance(facts, Progress):
            return dataclasses.asdict(facts)
        items = [(file.id, file.run, facts[file.id]) for file in files]
        runs = {file.run: summary.run_of(file.path) for file in files}
        times, unreadable_times = summary.run_times(runs)
        data = summary.summarize(items, times=times, unreadable_times=unreadable_times)
        data["partial_recordings"] = summary.run_scopes(
            {name: runs[name] for name in data["runs"]}, data["launch_blocks"]
        )
        # The page shows the lines of a partial recording as the summary command words them.
        data["partial_notes"] = summary_text.partial_recording_notes(data)
        data["recordings"] = recording_pairs.recording_totals(self._recordings(files), facts)
        return {"state": "done", "truncated": len(files) == summary.MAX_TRACES} | data

    def comparison(self, before: str | None, after: str | None) -> dict:
        """Return the comparison of two recordings by their ids, or the progress of the summary."""
        files = self._summed_files()
        facts = self._facts_or_progress(files)
        if isinstance(facts, Progress):
            return dataclasses.asdict(facts)
        recordings = self._recordings(files)
        return {"state": "done"} | recording_pairs.compare_pair(recordings, facts, before, after)

    def _recordings(self, files: Sequence[SummaryFile]) -> list[recording_pairs.Recording]:
        labels = _root_labels([_base(root) for root in self.roots])
        members = [(file.id, file.path, file.run) for file in files]
        return recording_pairs.find_recordings(members, self.roots, labels)

    def _facts_or_progress(
        self, files: Sequence[SummaryFile]
    ) -> recording_pairs.KnownFacts | Progress:
        """Return the facts of each file by its id, or the progress while a thread reads them."""
        if not self._background:
            self._read_pending_facts(files)
        with self._lock:
            missing = [file for file in files if file.stamp not in self._facts]
            if missing:
                idle = self._summing is None or not self._summing.is_alive()
                if idle and not self._closed.is_set():
                    self._summing = threading.Thread(
                        target=self._read_pending_facts, args=(missing,), daemon=True
                    )
                    self._summing.start()
                return Progress(done=len(files) - len(missing), total=len(files))
            # The facts of files that changed or went leave the memory.
            current = {file.stamp for file in files}
            for stamp in [stamp for stamp in self._facts if stamp not in current]:
                del self._facts[stamp]
            return {file.id: self._facts[file.stamp] for file in files}

    def close(self, timeout: float = 5.0) -> None:
        """Stop the summary thread before its next trace and wait for it, as a stopping server does.

        The wait lets a pool of processes shut down and free its semaphores before the
        program ends, which would otherwise report them as leaked.
        """
        self._closed.set()
        thread = self._summing
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)

    def _summed_files(self) -> list[SummaryFile]:
        found: list[SummaryFile] = []
        bases = [_base(root) for root in self.roots]
        labels = _root_labels(bases)
        for index, (root, base, name) in enumerate(zip(self.roots, bases, labels, strict=True)):
            for path in summary.trace_files(root, summary.MAX_TRACES - len(found)):
                try:
                    stat = path.stat()
                except OSError:
                    continue
                run = _run_label(base, name, summary.run_of(path))
                stamp = (str(path), stat.st_mtime_ns, stat.st_size)
                found.append(
                    SummaryFile(f"{index}/{path.relative_to(base).as_posix()}", path, run, stamp)
                )
        return found

    def _read_pending_facts(self, files: Sequence[SummaryFile]) -> None:
        with self._lock:
            pending = [file for file in files if file.stamp not in self._facts]
        if self._background and self._processes:
            try:
                paths = [file.path for file in pending]
                with contextlib.closing(summary.read_many(paths, processes=True)) as found:
                    for file, facts in zip(pending, found, strict=True):
                        if self._closed.is_set():
                            return
                        with self._lock:
                            self._facts[file.stamp] = facts
            except Exception:  # noqa: BLE001 - the files left over are read one by one below
                traceback.print_exc(file=sys.stderr)
        for file in pending:
            if self._closed.is_set():
                return
            with self._lock:
                if file.stamp in self._facts:
                    continue
            try:
                facts = summary.read_facts(file.path)
            except Exception:  # noqa: BLE001 - one odd file must not stop the summary of the rest
                traceback.print_exc(file=sys.stderr)
                facts = None
            with self._lock:
                self._facts[file.stamp] = facts

    def _resolve(self, trace_id: str) -> Listed | None:
        """Return the trace file that an id names under the roots, also beyond the listing."""
        index, _, relative = trace_id.partition("/")
        parts = pathlib.PurePosixPath(relative).parts
        if not index.isdigit() or int(index) >= len(self.roots) or not parts:
            return None
        if relative.startswith("/") or any(part.startswith(".") for part in parts):
            return None
        root = self.roots[int(index)]
        base = _base(root)
        path = base.joinpath(*parts)
        if root.is_file() and path != root:
            return None
        # The listing walks no linked folder, therefore no id leads through one either.
        if any(folder.is_symlink() for folder in [*path.parents][: len(parts) - 1]):
            return None
        if path.suffix != ".npz" or not path.is_file() or set(parts) & summary.SKIPPED_FOLDERS:
            return None
        label = _root_labels([_base(other) for other in self.roots])[int(index)]
        return Listed(trace_id, path, path.name, _folder(label, base, path))

    def load(self, trace_id: str) -> LoadedTrace:
        """Return a trace of the roots with its overview, from memory while its file is the same."""
        with self._lock:
            item = self._listed.get(trace_id)
        if item is None:
            item = self._resolve(trace_id)
        if item is None:
            raise NotFound(f"no listed trace has the id {trace_id}")
        # The counts of a GPU check join the overview, therefore a new check renews the entry too.
        checked = validate.summary_path(item.path)
        # A new timing of the recording renews the entry, since it makes the launch exact.
        timed = item.path.parent / kernel_times.TIMES_FILE
        try:
            key = (item.path, _stamp(item.path), _stamp(checked), _stamp_if_present(timed))
            with self._lock:
                if key in self._cache:
                    self._cache.move_to_end(key)
                    return self._cache[key]
            trace = Trace.load(item.path)
        except FileNotFoundError:
            self.listing()
            raise NotFound(f"the trace {trace_id} no longer exists") from None
        kernel = str(trace.metadata.get("kernel", ""))
        counts = validate.measured_counts(item.path, kernel, self._check_rows(checked))
        resources = kernel_times.trace_launch_resources(item.path, trace.metadata)
        overview = trace_reports.overview(trace, resources)
        entry = LoadedTrace(trace, _with_measurements(overview, counts), resources)
        with self._lock:
            self._cache[key] = entry
            while len(self._cache) > MAX_CACHED:
                self._cache.popitem(last=False)
        return entry


class GuiServer(http.server.ThreadingHTTPServer):
    """The HTTP server of the GUI, with its library and the host names it answers to."""

    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        library: Library,
        allowed_hosts: Sequence[str] = (),
    ) -> None:
        bound = address[0].strip("[]").lower()
        if ":" in bound:
            self.address_family = socket.AF_INET6
        super().__init__((bound, address[1]), GuiRequestHandler)
        self.library = library
        hosts = set(LOOPBACK_HOSTS) | {host.strip("[]").lower() for host in allowed_hosts}
        if bound not in WILDCARD_HOSTS:
            # A host name or a short address such as 127.2 binds to an address that the
            # printed page address names, so both the name and that address are allowed.
            hosts |= {bound, str(self.server_address[0]).lower()}
        self.allowed_hosts = frozenset(hosts)

    @property
    def url(self) -> str:
        """Return the address of the page, on localhost for a server on every address."""
        host = str(self.server_address[0])
        if host in WILDCARD_HOSTS:
            host = "localhost"
        elif ":" in host:
            host = f"[{host}]"
        return f"http://{host}:{self.server_address[1]}/"


class GuiRequestHandler(http.server.BaseHTTPRequestHandler):
    """Routes of the GUI: the page, its static files, and the JSON API."""

    server_version = f"LaneScope/{__version__}"

    @property
    def app(self) -> GuiServer:
        """Return the server with the library and the allowed hosts."""
        assert isinstance(self.server, GuiServer)
        return self.server

    def do_GET(self) -> None:
        """Answer the page, a static file, or a read-only API route."""
        self._respond(lambda: self._get(urllib.parse.urlsplit(self.path)))

    def do_POST(self) -> None:
        """Answer the what-if route, the one route with a JSON body."""
        self._respond(self._post)

    def log_message(self, format: str, *args) -> None:
        """Leave requests unlogged, since the page sends one per slider step."""

    def _get(self, url: urllib.parse.SplitResult) -> tuple[int, str, bytes]:
        if url.path in ("/", "/index.html"):
            return _static("index.html")
        if url.path.startswith("/static/"):
            return _static(url.path.removeprefix("/static/"))
        return _json_answer(answer_get(self.app.library, url.path, _query(url.query)))

    def _post(self) -> tuple[int, str, bytes]:
        if urllib.parse.urlsplit(self.path).path != "/api/whatif":
            raise NotFound(f"no route {self.path}")
        if self.headers.get_content_type() != "application/json":
            raise ValueError("the what-if route takes a JSON body")
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= MAX_BODY:
            raise ValueError(f"the request body must hold 1 to {MAX_BODY} bytes")
        try:
            body = json.loads(self.rfile.read(length))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"the request body is no JSON ({error})") from error
        return _json_answer(answer_post(self.app.library, "/api/whatif", body))

    def _respond(self, route: Callable[[], tuple[int, str, bytes]]) -> None:
        if not self._host_allowed():
            self._send(403, *_error("the server answers only to its own host names"))
            return
        if self.path.startswith("/api/") and not self._same_origin():
            self._send(403, *_error("the API answers only its own page"))
            return
        try:
            status, kind, payload = route()
        except NotFound as error:
            status, kind, payload = 404, *_error(str(error))
        except ValueError as error:
            status, kind, payload = 400, *_error(str(error))
        except OSError as error:
            status, kind, payload = 400, *_error(f"cannot read the file ({error.strerror})")
        except Exception:  # noqa: BLE001 - the page needs an answer, the log keeps the cause
            traceback.print_exc(file=sys.stderr)
            status, kind, payload = 500, *_error("the server failed, its log has the cause")
        self._send(status, kind, payload)

    def _host_allowed(self) -> bool:
        host = self.headers.get("Host")
        if not host:
            return False
        try:
            name = urllib.parse.urlsplit(f"//{host}").hostname
        except ValueError:
            return False
        return name is not None and name.lower() in self.app.allowed_hosts

    def _same_origin(self) -> bool:
        # Browsers mark each request with the site of the page that sends it. Another
        # port of this machine counts as another site, as it does for the browser.
        if self.headers.get("Sec-Fetch-Site") in ("cross-site", "same-site"):
            return False
        origin = self.headers.get("Origin")
        return origin is None or origin == f"http://{self.headers.get('Host')}"

    def _send(self, status: int, kind: str, payload: bytes) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            for name, value in SECURITY_HEADERS.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            # The page cancels a request once a newer one replaces it, such as on a slider.
            self.close_connection = True


def answer_get(library: Library, path: str, query: dict[str, str]) -> dict:
    """Return the answer of a read-only API route of the page."""
    if path == "/api/info":
        return {"version": __version__, "roots": [str(root) for root in library.roots]}
    if path == "/api/traces":
        return library.listing()
    if path == "/api/summary":
        return library.summary()
    if path == "/api/comparison":
        return library.comparison(query.get("before"), query.get("after"))
    if path == "/api/tpu":
        return library.tpu_results()
    route = TRACE_ROUTES.get(path)
    if route is None:
        raise NotFound(f"no route {path}")
    return route(library.load(_required_parameter(query, "id")), query)


def answer_post(library: Library, path: str, body: object) -> dict:
    """Return the answer of the what-if route, the one route with a JSON body."""
    if path != "/api/whatif":
        raise NotFound(f"no route {path}")
    if not isinstance(body, dict):
        raise ValueError("the request body must be a JSON object")
    loaded = library.load(_field(body, "id", str))
    bounds = _field(body, "buffer", dict)
    buffer = _buffer(_field(bounds, "start", int), _field(bounds, "size", int))
    return _whatif(loaded, buffer, body)


def _trace_route(loaded: LoadedTrace, query: dict[str, str]) -> dict:
    return loaded.overview


def _patterns_route(loaded: LoadedTrace, query: dict[str, str]) -> dict:
    return trace_reports.patterns(
        loaded.trace, _integer(query, "pc"), _space(_required_parameter(query, "space"))
    )


def _access_route(loaded: LoadedTrace, query: dict[str, str]) -> dict:
    return trace_reports.access(loaded.trace, _integer(query, "row"))


def _buffer_route(loaded: LoadedTrace, query: dict[str, str]) -> dict:
    """Return the facts of a typed buffer, or of the buffer that the search of an instruction uses.

    A search that fails, such as on a buffer that cuts through an access, leaves the range
    of the instruction grown through the instructions that overlap it.
    """
    if "size" in query:
        return _buffer_facts(
            loaded.trace,
            _buffer(_required_parameter(query, "start"), _required_parameter(query, "size")),
        )
    pc = _integer(query, "pc")
    try:
        searched = loaded.suggest(None, pc)["buffer"]
    except ValueError:
        return _buffer_facts(loaded.trace, infer_buffer(loaded.trace, pc))
    return _buffer_facts(loaded.trace, Buffer(searched["start"], searched["size"]))


def _suggest_route(loaded: LoadedTrace, query: dict[str, str]) -> dict:
    buffer = None
    if "size" in query:
        buffer = _buffer(_required_parameter(query, "start"), _required_parameter(query, "size"))
    pc = _integer(query, "pc") if "pc" in query else None
    return loaded.suggest(buffer, pc)


TRACE_ROUTES: dict[str, Callable[[LoadedTrace, dict[str, str]], dict]] = {
    "/api/trace": _trace_route,
    "/api/patterns": _patterns_route,
    "/api/access": _access_route,
    "/api/buffer": _buffer_route,
    "/api/suggest": _suggest_route,
}


def serve(
    paths: Sequence[pathlib.Path],
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    allowed_hosts: Sequence[str] = (),
    open_browser: bool = False,
    processes: bool = False,
) -> None:
    """Serve the GUI for the traces under `paths` until the process is stopped."""
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise ValueError(f"no such file or folder: {', '.join(missing)}")
    try:
        server = GuiServer((host, port), Library(paths, processes=processes), allowed_hosts)
    except OSError as error:
        if error.errno != errno.EADDRINUSE:
            raise
        raise ValueError(
            f"port {port} is in use, perhaps by another lanescope gui. Start this one with "
            "another --port, such as --port 0 for any free port."
        ) from None
    has_traces = any(_trace_files(root) for root in server.library.roots)
    tpu_files = None if has_traces else server.library.tpu_results()
    skipped = tpu_files["skipped"] if tpu_files else []
    for file in skipped[:SHOWN_SKIPPED]:
        note = f"lanescope: skipped {printable(file['name'])}, since {file['reason']}"
        print(note, file=sys.stderr, flush=True)
    if len(skipped) > SHOWN_SKIPPED:
        more = plural(len(skipped) - SHOWN_SKIPPED, "more JSON file")
        print(f"lanescope: skipped {more} without a TPU result", file=sys.stderr, flush=True)
    if tpu_files and not tpu_files["results"]:
        print(
            f"lanescope: found no trace files in {', '.join(str(path) for path in paths)}. "
            "lanescope record --out FOLDER -- ./my_app records a program, and "
            "lanescope gui --demo shows the demo kernels.",
            file=sys.stderr,
            flush=True,
        )
    print(f"LaneScope GUI on {server.url} (stop with Ctrl+C)")
    if open_browser:
        print("Opening this address in the browser.", flush=True)
        webbrowser.open(server.url)
    else:
        print("Open this address in a browser, or start lanescope gui with --open.", flush=True)
    # A stop by the process manager or a closed terminal ends the server as Ctrl+C
    # does, which lets the caller remove its temporary folders. A signal that the
    # caller ignores, such as SIGHUP under nohup, stays ignored.
    if threading.current_thread() is threading.main_thread():
        for number in STOP_SIGNALS:
            if signal.getsignal(number) is signal.SIG_DFL:
                signal.signal(number, _interrupt)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.library.close()
        server.server_close()


def _interrupt(signum: int, frame: object) -> None:
    # A closed terminal sends SIGHUP again, which would cut the cleanup short, so the
    # first stop signal turns the rest off.
    for number in STOP_SIGNALS:
        signal.signal(number, signal.SIG_IGN)
    raise KeyboardInterrupt


def _whatif(loaded: LoadedTrace, buffer: Buffer, body: dict) -> dict:
    trace = loaded.trace
    change = trace_reports.change_from_params(body.get("change"))
    change.check(buffer)
    end = buffer.end + change.extra_bytes(buffer)
    if end > MAX_BLOCK_SHARED:
        raise ValueError(
            f"the changed buffer would end at byte {end:,}, beyond the {MAX_BLOCK_SHARED:,} bytes "
            "of shared memory that a block can have on any GPU"
        )
    kept = _kept_pcs(body["change"].get("kept_pcs", []))
    data = trace_reports.whatif(trace, buffer, change, loaded.launch_resources, kept)
    element = _element_bytes(_widths(trace, buffer))
    data["element_bytes"] = element
    launch = data["launch"]
    data["forms"] = codegen.layout_change_code(
        buffer,
        change,
        element,
        dynamic=launch is not None and launch["static_buffer"] is False,
    )
    data["totals"] = _totals(loaded.overview, data["instructions"])
    row = body.get("row")
    if row is not None:
        if not isinstance(row, int) or isinstance(row, bool):
            raise ValueError("row must be an integer")
        data["access"] = trace_reports.access_after(trace, buffer, change, row, kept)
    return data


def _kept_pcs(texts: object) -> list[int]:
    """Return the PCs of the stores that a change leaves in place, from texts such as 0x120."""
    if not isinstance(texts, list) or not all(isinstance(text, str) for text in texts):
        raise ValueError("kept_pcs must be a list of PCs such as 0x120")
    return [int(text, 16) for text in texts]


def _totals(overview: dict, changed: list[dict]) -> dict:
    """Return the achieved and excess counts of each unit before and after a change."""
    totals = {
        unit: {
            "achieved": [total["achieved"]] * 2,
            "excessive": [total["excessive"]] * 2,
        }
        for unit, total in overview["totals"].items()
    }
    for item in changed:
        unit = totals[item["before"]["unit"]]
        for name in ("achieved", "excessive"):
            unit[name][1] += item["after"][name] - item["before"][name]
    return {
        unit: {name: {"before": pair[0], "after": pair[1]} for name, pair in counts.items()}
        for unit, counts in totals.items()
    }


def _with_measurements(
    overview: dict, counts: dict[tuple[int, str], tuple[float | None, str]] | None
) -> dict:
    """Return the overview with the Nsight Compute count of each instruction that a check has."""
    if not counts:
        return overview
    records, matched, total = [], 0, 0
    for record in overview["instructions"]:
        found = counts.get((int(record["pc"], 16), MEASURED_QUANTITY[record["unit"]]))
        if found is not None:
            value, sass = found
            agrees = value is not None and round(value) == record["achieved"]
            record = record | {"measured": {"achieved": value, "sass": sass, "agrees": agrees}}
            total += 1
            matched += agrees
        records.append(record)
    return overview | {"instructions": records, "measured": {"matched": matched, "total": total}}


def _buffer_facts(trace: Trace, buffer: Buffer) -> dict:
    """Return a buffer with the size of its elements and the row sizes that fit it.

    The facts also give the highest end of a buffer, which the page checks before it
    sends a typed buffer.
    """
    widths = _widths(trace, buffer)
    widest = int(widths.max()) if widths.size else 4
    unit = max(widest, 4)
    return {
        "start": buffer.start,
        "size": buffer.size,
        "element_bytes": _element_bytes(widths),
        "widest": widest,
        "row_sizes": [size for size in ranking.divisors(buffer.size) if size % unit == 0],
        "max_end": MAX_BUFFER_END,
    }


def _element_bytes(widths: np.ndarray) -> int:
    # Vector loads of a float tile still hold floats, so the narrowest access names the element.
    return int(widths.min()) if widths.size else 4


def _widths(trace: Trace, buffer: Buffer) -> np.ndarray:
    inside = lanes_inside(trace, buffer).any(axis=1)
    return trace.width[inside]


def _buffer(start: object, size: object) -> Buffer:
    buffer = Buffer(_as_integer("start", start), _as_integer("size", size))
    if buffer.end > MAX_BUFFER_END:
        raise ValueError(f"a shared buffer must end at or below {MAX_BUFFER_END:#x}")
    return buffer


def _space(text: str) -> Space:
    try:
        return Space[text.upper()]
    except KeyError:
        raise ValueError("space must be shared or global") from None


def _query(text: str) -> dict[str, str]:
    pairs = urllib.parse.parse_qsl(text, keep_blank_values=True, max_num_fields=16)
    return dict(pairs)


def _required_parameter(query: dict[str, str], name: str) -> str:
    if name not in query:
        raise ValueError(f"the request needs the parameter {name}")
    return query[name]


def _integer(query: dict[str, str], name: str) -> int:
    return _as_integer(name, _required_parameter(query, name))


def _as_integer(name: str, value: object) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str):
        try:
            return int(value, 0)
        except ValueError:
            pass
    raise ValueError(f"{name} must be an integer, such as 288 or 0x120")


def _field(body: dict, name: str, kind: type[Field]) -> Field:
    value = body.get(name)
    if not isinstance(value, kind) or isinstance(value, bool):
        raise ValueError(f"the request body needs {name} as {kind.__name__}")
    return value


def _trace_files(root: pathlib.Path) -> list[pathlib.Path]:
    """Return the .npz files of a root that the picker may list, one past its limit."""
    if root.is_file() or not root.exists():
        return [root] if root.suffix == ".npz" and root.is_file() else []
    return summary.trace_files(root, MAX_LISTED + 1)


def _fair_shares(available: Sequence[int], cap: int) -> list[int]:
    """Return how many files each root lists: equal parts of the cap, the rest to larger roots."""
    shares = [0] * len(available)
    left = cap
    order = sorted(range(len(available)), key=lambda index: available[index])
    for position, index in enumerate(order):
        shares[index] = min(available[index], left // (len(order) - position))
        left -= shares[index]
    return shares


def _base(root: pathlib.Path) -> pathlib.Path:
    """Return the folder that the ids of a root start from: the root, or the folder of a file."""
    return root.parent if root.is_file() else root


def _root_labels(bases: Sequence[pathlib.Path]) -> list[str]:
    """Return the shortest end of each folder path that tells it apart, such as a/out and b/out."""
    labels = []
    for base in bases:
        others = {other for other in bases if other != base}
        depth = 1
        while depth < len(base.parts) and any(
            other.parts[-depth:] == base.parts[-depth:] for other in others
        ):
            depth += 1
        labels.append("/".join(base.parts[-depth:]))
    return labels


def _run_label(base: pathlib.Path, name: str, run: pathlib.Path) -> str:
    """Return the name of a run below a folder of the page, such as run1 or demo/a.npz."""
    return name if run == base else f"{name}/{run.relative_to(base).as_posix()}"


def _folder(label: str, base: pathlib.Path, path: pathlib.Path) -> str:
    parent = path.parent.relative_to(base).as_posix()
    return label if parent == "." else f"{label}/{parent}"


def _file_facts(path: pathlib.Path) -> dict | None:
    """Return the size, the age, and the kernel of a trace file, or None once it vanished."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    try:
        kernel = read_metadata(path).get("kernel")
    except (ValueError, OSError):
        kernel = None
    return {
        "bytes": stat.st_size,
        "modified": int(stat.st_mtime),
        "kernel": kernel if isinstance(kernel, str) else None,
    }


def _stamp(path: pathlib.Path | None) -> tuple[int, int] | None:
    """Return the change time and the size of a file, or None for no file."""
    if path is None:
        return None
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def _stamp_if_present(path: pathlib.Path) -> tuple[int, int] | None:
    """Return the stamp of a file, or None where it does not exist."""
    try:
        return _stamp(path)
    except FileNotFoundError:
        return None


def _static(name: str) -> tuple[int, str, bytes]:
    if not STATIC_NAME.fullmatch(name):
        raise NotFound(f"no static file {name}")
    path = STATIC / name
    if not path.is_file():
        raise NotFound(f"no static file {name}")
    return 200, STATIC_TYPES[path.suffix], path.read_bytes()


def _json_answer(data: object) -> tuple[int, str, bytes]:
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    return 200, "application/json", payload


def _error(message: str) -> tuple[str, bytes]:
    return "application/json", json.dumps({"error": message}).encode()
