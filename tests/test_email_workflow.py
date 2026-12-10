"""The n8n workflow in automation/n8n is valid JSON, wired end to end, and its code nodes run."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "automation" / "n8n" / "stegoshield_email_workflow.json"
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")


def load():
    return json.loads(PATH.read_text(encoding="utf-8"))


def code_of(name):
    return next(n for n in load()["nodes"] if n["name"] == name)["parameters"]["jsCode"]


def test_workflow_file_is_current():
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_workflow", PATH.with_name("build_workflow.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert json.loads(json.dumps(module.WORKFLOW)) == load(), "run python automation/n8n/build_workflow.py"


def test_workflow_is_wired_from_email_to_popup():
    wf = load()
    names = {n["name"] for n in wf["nodes"]}
    assert len(names) == len(wf["nodes"])
    for src, outs in wf["connections"].items():
        assert src in names
        for branch in outs["main"]:
            for link in branch:
                assert link["node"] in names
    chain = ["Email trigger", "Split images", "Check image", "Summarise", "Needs a popup?", "Send popup"]
    for a, b in zip(chain, chain[1:]):
        assert any(l["node"] == b for br in wf["connections"][a]["main"] for l in br), (a, b)


def test_images_go_to_analyze_as_the_file_field():
    node = next(n for n in load()["nodes"] if n["name"] == "Check image")
    p = node["parameters"]
    assert p["url"].endswith("/analyze") and p["method"] == "POST"
    assert p["bodyParameters"]["parameters"][0]["name"] == "file"
    assert node["onError"] == "continueRegularOutput"  # one bad image must not stop the rest


def run_code(js, items):
    harness = (
        f"const items = {json.dumps(items)};\n"
        "const $input = { all: () => items };\n"
        "const $json = items[0].json || {};\n"
        "const $ = () => ({ item: { json: { file: 'a.png', from: 'x@y.z', subject: 's' } } });\n"
        f"const fn = new Function('$input', '$json', '$', {json.dumps(js)});\n"
        "console.log(JSON.stringify(fn($input, $json, $)));\n"
    )
    done = subprocess.run(["node", "-e", harness], capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


@needs_node
def test_only_images_are_passed_on():
    email = {"json": {"from": {"text": "a@b.c"}, "subject": "hi"},
             "binary": {"attachment_0": {"fileName": "p.png", "mimeType": "image/png"},
                        "attachment_1": {"fileName": "doc.pdf", "mimeType": "application/pdf"},
                        "attachment_2": {"fileName": "photo.JPG", "mimeType": "application/octet-stream"},
                        "attachment_3": {"fileName": "anim.gif", "mimeType": "image/gif"}}}
    out = run_code(code_of("Split images"), [email])
    assert [o["json"]["file"] for o in out] == ["p.png", "photo.JPG"]


@needs_node
@pytest.mark.parametrize("answer,alert,priority", [
    ({"verdict": "STEGO_DETECTED", "confidence": 0.9}, True, 5),
    ({"verdict": "UNCERTAIN", "confidence": 0.3}, True, 3),
    ({"verdict": "CLEAN", "confidence": 0.1}, False, 1),
    ({"error": {"message": "boom"}}, True, 3),
])
def test_summary_decides_who_gets_a_popup(answer, alert, priority):
    out = run_code(code_of("Summarise"), [{"json": answer}])["json"]
    assert out["alert"] is alert and out["priority"] == priority and "a.png" in out["message"]
