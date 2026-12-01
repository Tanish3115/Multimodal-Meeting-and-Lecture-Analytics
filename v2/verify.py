"""Check the V2 API against existing real meeting and lecture recordings."""

from html.parser import HTMLParser
from urllib.parse import urljoin

import httpx

from ml.retrieval import terms


class WorkspaceMarkup(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.scripts = []

    def handle_starttag(self, tag, attrs):
        self.ids.update(value for key, value in attrs if key == "id")
        if tag == "script" and dict(attrs).get("src"):
            self.scripts.append(dict(attrs)["src"])


def verify(client):
    home = client.get("/", follow_redirects=True)
    home.raise_for_status()
    markup = WorkspaceMarkup()
    markup.feed(home.text)
    assert home.url.path == "/workspace/" and "root" in markup.ids and markup.scripts
    for script in markup.scripts:
        asset = client.get(urljoin(str(home.url), script)).raise_for_status()
        assert "javascript" in asset.headers["content-type"]
    ui = "/workspace/api"
    assert client.get(ui + "/health").raise_for_status().json()["features"]["v2_evidence_search"]
    assert any(model["source"] == "project-trained" for model in
               client.get(ui + "/models").raise_for_status().json()["models"])
    workspace_library = client.get(ui + "/recordings").raise_for_status().json()
    assert "stats" in workspace_library
    response = client.get("/api/recordings")
    response.raise_for_status()
    assert {r["id"] for r in workspace_library["recordings"]} <= {r["id"] for r in response.json()}
    covered = set()
    for rec in response.json():
        url = "/api/recordings/" + rec["id"]
        detail = client.get(url).raise_for_status().json()
        if not detail["segments"]:
            continue
        query_terms = terms(detail["segments"][0]["text"])
        if not query_terms:
            continue
        context = {row["id"]: row for row in detail["segments"]}
        result = client.post("/workspace" + url + "/search", json={"query": " ".join(query_terms[:6]),
                                                   "include_slides": bool(detail["slides"])}).raise_for_status().json()
        assert result["model"]["origin"].startswith("random_init")
        assert result["matches"]
        for match in result["matches"]:
            assert all(context[row["id"]] == row for row in match["segments"])
        missing = client.post(url + "/search", json={"query": "zzqvnonexistenttermzzqv"}).raise_for_status()
        assert missing.json()["matches"] == []
        media = client.get("/workspace" + url + "/media", headers={"Range": "bytes=0-63"})
        assert media.status_code == 206 and len(media.content) == 64
        covered.add(rec["media_type"])
        if detail["slides"]:
            slide = detail["slides"][0]
            response = client.get(f"/workspace/api/slides/{slide['id']}/image", headers={"Range": "bytes=0-63"})
            assert response.status_code == 206 and len(response.content) == 64
            covered.add("slide")
        print(f"Checked {rec['kind']} {rec['id']} ({rec['media_type']}, {len(detail['slides'])} slides)")
    assert {"audio", "video", "slide"} <= covered, f"Missing real recording coverage: {covered}"
    forbidden = client.get("/", headers={"Host": "example.org"})
    assert forbidden.status_code == 400


def temporal_probe(client):
    """Measure timestamp hits on three slide-title queries from the saved syntax lecture."""
    url = "/api/recordings/793c364b-725b-4a20-a856-1b0bf012610a"
    probes = [
        ("What is syntax analysis?", 0),
        ("What is context free grammar?", 70),
        ("What is the role of pushdown automata?", 150),
    ]
    for query, timestamp in probes:
        ranks = {}
        for use_slides in (False, True):
            result = client.post(url + "/search", json={"query": query, "include_slides": use_slides})
            matches = result.raise_for_status().json()["matches"]
            ranks["transcript + OCR" if use_slides else "transcript"] = next(
                (index for index, match in enumerate(matches, 1)
                 if match["segments"][0]["start"] - 5 <= timestamp <= match["segments"][-1]["end"] + 5),
                None,
            )
        print(f"{query} ({timestamp}s) {ranks}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temporal-probe", action="store_true")
    args = parser.parse_args()
    with httpx.Client(base_url="http://127.0.0.1:8019", timeout=20) as client:
        verify(client)
        if args.temporal_probe:
            temporal_probe(client)
