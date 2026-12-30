"""Exercise the hosted and single-file visualizers in Chrome."""

import json
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread

from playwright.sync_api import expect, sync_playwright


DAGRE = Path("visualizer/target/node_modules/dagre/dist/dagre.min.js")
RESNET = Path("examples/resnet_head.webnn")
REFERENCE = Path("examples/format_reference.webnn")


def cargo(*args):
    return subprocess.check_output(["cargo", "run", "--quiet", "--locked", *args])


def check_page(browser, url, graphs):
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.route("https://cdn.jsdelivr.net/npm/dagre@0.8.5/dist/dagre.min.js",
               lambda route: route.fulfill(path=DAGRE))
    page.add_init_script("window.savedWasm = window.WebAssembly; window.WebAssembly = undefined")
    page.goto(url)
    picker = page.locator("#file-input")
    error = page.locator("#load-error")

    def node(name):
        return page.locator(f'[data-node-id="{name}"]')

    expect(node("probs")).to_be_visible()

    # The initial graph is usable without WASM. A failed initialization can be retried.
    picker.set_input_files(REFERENCE)
    expect(error).to_contain_text("WebAssembly")
    expect(node("probs")).to_be_visible()
    page.evaluate("window.WebAssembly = window.savedWasm")
    picker.set_input_files(REFERENCE)
    expect(node("left")).to_be_visible()
    expect(node("right")).to_be_visible()
    expect(error).to_be_hidden()
    node("input").click()
    expect(page.locator(".shape-badge")).to_have_text("[batch(maxSize:8), 4]")
    node("inline_mask").click()
    expect(page.locator("#sidebar-content")).to_contain_text("inlineBytes")
    node("sum").click()
    expect(page.locator("#sidebar-content")).to_contain_text("metadata")

    for path, native in graphs.items():
        assert page.evaluate("text => parseGraph(text)", path.read_text()) == native

    literal = REFERENCE.read_text().replace('"reference"', '"<img>"')
    picker.set_input_files({"name": "literal.webnn", "mimeType": "text/plain", "buffer": literal.encode()})
    expect(page.locator("#sidebar.visible")).to_have_count(0)
    node("sum").click()
    expect(page.locator("#sidebar-content")).to_contain_text("<img>")
    expect(page.locator("#sidebar-content img")).to_have_count(0)

    for name, text, message in [
        ("graph.json", "{}", "Choose a .webnn"),
        ("graph.webnn", "{}", "parse error"),
        ("bad.webnn", 'webnn_graph "x" v1 { inputs { <img> } }', "<img>"),
        ("unknown.webnn", REFERENCE.read_text().replace("concat(left", "concat(missing"),
         "unknown reference 'missing'"),
    ]:
        picker.set_input_files({"name": name, "mimeType": "text/plain", "buffer": text.encode()})
        expect(error).to_contain_text(message)
        expect(error.locator("img")).to_have_count(0)
        expect(node("left")).to_be_visible()

    page.evaluate("""text => {
        const dataTransfer = new DataTransfer();
        dataTransfer.items.add(new File([text], 'resnet.webnn'));
        document.dispatchEvent(new DragEvent('drop', {dataTransfer}));
    }""", RESNET.read_text())
    expect(node("probs")).to_be_visible()
    expect(node("left")).to_have_count(0)
    expect(error).to_be_hidden()
    page.locator("#fit-btn").click()
    for ext in ["svg", "png"]:
        with page.expect_download() as download:
            page.locator(f"#export-{ext}-btn").click()
        assert download.value.path().stat().st_size > 0
    assert not errors, errors
    page.close()


def main():
    graphs = {p: json.loads(cargo("--example", "graph_json", "--", "dump", p))
              for p in (RESNET, REFERENCE)}
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        html = Path(tmp) / "graph.html"
        html.write_bytes(cargo("--bin", "webnn-graph", "--", "emit-html", RESNET))
        browser = pw.chromium.launch(executable_path=shutil.which("google-chrome"))
        check_page(browser, html.as_uri(), graphs)
        with ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory="docs")) as server:
            Thread(target=server.serve_forever, daemon=True).start()
            try:
                check_page(browser, f"http://127.0.0.1:{server.server_port}/", graphs)
            finally:
                server.shutdown()
        browser.close()


if __name__ == "__main__":
    main()
