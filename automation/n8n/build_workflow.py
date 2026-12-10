"""Writes stegoshield_email_workflow.json (import it in n8n: Workflows > Import from file).

Run: python automation/n8n/build_workflow.py
"""
import json
from pathlib import Path

SPLIT_JS = """// One item per image attachment (PNG, BMP, JPEG). Everything else in the email is ignored.
const okType = /^image\\/(png|jpeg|bmp)$/i, okName = /\\.(png|jpe?g|bmp)$/i;
const out = [];
$input.all().forEach((item, i) => {
  for (const [key, file] of Object.entries(item.binary || {})) {
    const name = file.fileName || key;
    if (!(okType.test(file.mimeType || '') || okName.test(name))) continue;
    out.push({
      json: { from: (item.json.from && item.json.from.text) || 'unknown', subject: item.json.subject || '', file: name },
      binary: { data: file },
      pairedItem: { item: i },
    });
  }
});
return out;"""

SUMMARY_JS = """// Turns the StegoShield answer into one alert message. CLEAN stays quiet.
const src = $('Split images').item.json;
const r = $json;
const base = 'http://localhost:8765'; // only used to print the report link
let verdict = r.verdict, title, priority, tags;
if (verdict === 'STEGO_DETECTED') { title = 'Hidden data detected'; priority = 5; tags = 'rotating_light'; }
else if (verdict === 'UNCERTAIN') { title = 'Image inconclusive'; priority = 3; tags = 'warning'; }
else if (verdict === 'CLEAN') { title = 'Image clean'; priority = 1; tags = 'white_check_mark'; }
else { verdict = 'ERROR'; title = 'Image could not be checked'; priority = 3; tags = 'x'; }
const lines = [`File: ${src.file}`, `From: ${src.from}`, `Subject: ${src.subject}`];
if (r.assessment && r.assessment.verdict_label) lines.push(`Result: ${r.assessment.verdict_label}`);
if (Number.isFinite(r.confidence)) lines.push(`Combined score: ${r.confidence.toFixed(2)}`);
const why = ((r.decision && r.decision.reasons) || []).filter(x => x.blocking).map(x => x.title);
if (why.length) lines.push(`Why: ${why.join('; ')}`);
if (verdict === 'ERROR') lines.push(`Error: ${(r.error && (r.error.message || r.error.description)) || r.detail || 'no answer from StegoShield'}`);
if (r.report && r.report.html_url) lines.push(`Report: ${base}${r.report.html_url}`);
if (verdict === 'CLEAN') lines.push('A clean result does not prove the image is safe.');
return { json: { ...src, verdict, alert: verdict !== 'CLEAN', title, priority, tags, message: lines.join('\\n') } };"""


def link(node):
    return {"node": node, "type": "main", "index": 0}


WORKFLOW = {
    "name": "StegoShield email image check",
    "nodes": [
        {"parameters": {"content": "## StegoShield email check\nSetup: docs/email_automation.md\n1. Pick your IMAP credential on 'Email trigger'.\n2. Check the StegoShield address on 'Check image'.\n3. Change the ntfy topic on 'Send popup'.", "height": 150, "width": 380},
         "name": "Notes", "type": "n8n-nodes-base.stickyNote", "typeVersion": 1, "position": [0, -200]},
        {"parameters": {"postProcessAction": "read", "format": "resolved", "options": {"downloadAttachments": True}},
         "name": "Email trigger", "type": "n8n-nodes-base.emailReadImap", "typeVersion": 2, "position": [0, 0]},
        {"parameters": {"jsCode": SPLIT_JS},
         "name": "Split images", "type": "n8n-nodes-base.code", "typeVersion": 2, "position": [240, 0]},
        {"parameters": {"method": "POST", "url": "http://localhost:8765/analyze", "sendBody": True, "contentType": "multipart-form-data",
                        "bodyParameters": {"parameters": [{"parameterType": "formBinaryData", "name": "file", "inputDataFieldName": "data"}]},
                        "options": {"timeout": 90000}},
         "name": "Check image", "type": "n8n-nodes-base.httpRequest", "typeVersion": 4.2, "position": [480, 0],
         "onError": "continueRegularOutput"},
        {"parameters": {"mode": "runOnceForEachItem", "jsCode": SUMMARY_JS},
         "name": "Summarise", "type": "n8n-nodes-base.code", "typeVersion": 2, "position": [720, 0]},
        {"parameters": {"conditions": {"boolean": [{"value1": "={{ $json.alert }}", "value2": True}]}},
         "name": "Needs a popup?", "type": "n8n-nodes-base.if", "typeVersion": 1, "position": [960, 0]},
        {"parameters": {"method": "POST", "url": "https://ntfy.sh/CHANGE-ME-stegoshield-alerts", "sendHeaders": True,
                        "headerParameters": {"parameters": [{"name": "Title", "value": "={{ $json.title }}"},
                                                            {"name": "Priority", "value": "={{ String($json.priority) }}"},
                                                            {"name": "Tags", "value": "={{ $json.tags }}"}]},
                        "sendBody": True, "contentType": "raw", "rawContentType": "text/plain", "body": "={{ $json.message }}", "options": {}},
         "name": "Send popup", "type": "n8n-nodes-base.httpRequest", "typeVersion": 4.2, "position": [1200, -80]},
    ],
    "connections": {
        "Email trigger": {"main": [[link("Split images")]]},
        "Split images": {"main": [[link("Check image")]]},
        "Check image": {"main": [[link("Summarise")]]},
        "Summarise": {"main": [[link("Needs a popup?")]]},
        "Needs a popup?": {"main": [[link("Send popup")], []]},
    },
    "settings": {"executionOrder": "v1"},
}

if __name__ == "__main__":
    out = Path(__file__).with_name("stegoshield_email_workflow.json")
    out.write_text(json.dumps(WORKFLOW, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")
