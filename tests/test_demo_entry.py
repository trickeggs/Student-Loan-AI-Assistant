"""Public entry points and the execution experiment share one product build."""
import json
import re
from urllib.parse import urlsplit

from fastapi.testclient import TestClient
import pytest

from src.runtime.demo_contracts import Compare, ROOT
from src.web.demo_api import variants
from src.web.demo_jobs import Conflict
from src.web.demo_server import exclusive_state, web_app


def test_loan_page_dependencies_are_local():
    with TestClient(web_app(None)) as client:
        page = client.get("/")
        assert page.status_code == 200 and page.url.path == "/demo"
        assert "学生贷款助手" in page.text
        assets = re.findall(r'(?:src|href)="(/static/[^"]+)"', page.text)
        assert {urlsplit(url).path for url in assets} == {
            "/static/loan.css", "/static/loan.js", "/static/loan-story.js", "/static/loan-privacy.js"}
        assert all(client.get(url).status_code == 200 for url in assets)
        assert client.get("/static/../data/case_resolution/seed_v1.json").status_code == 404
        assert client.post("/api/demo/runs", json={}).status_code in (404, 405)


def test_comparison_is_read_only_and_preserves_the_original_request():
    sample = json.loads((ROOT / "experiments/agent/comparison.json").read_bytes())
    request = dict(sample["request"], client_request_id="test-comparison")
    saved = Compare(axis="execution", request=request)
    arms = list(variants(saved))
    assert [k for k, _ in arms] == ["workflow", "react", "plan_execute"]
    assert len({r.client_request_id for _, r in arms}) == 3
    for mode, item in arms:
        assert item.agent.execution_mode == mode and not item.agent.allow_ticket_draft
        assert item.model_dump(exclude={"client_request_id", "agent"}) == sample["request"]
    for override in ({"agent": {"allow_ticket_draft": True}}, {"query": "Create a ticket for loan 4242."}):
        with pytest.raises(Conflict):
            list(variants(Compare(axis="execution", request={**request, **override})))


def test_running_simulators_require_separate_state(tmp_path):
    with exclusive_state(tmp_path):
        with pytest.raises(RuntimeError, match="separate --state"):
            with exclusive_state(tmp_path):
                pytest.fail("Concurrent startup can interrupt another conversation")
    with exclusive_state(tmp_path):
        assert (tmp_path / "server.sqlite3").is_file()
