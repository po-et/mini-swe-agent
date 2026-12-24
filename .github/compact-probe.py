"""Run from a mini-swe-agent checkout with its dependencies installed. No live model."""
import json
import sys
import threading
import tempfile
import uuid
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.metadata import version

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.litellm_model import LitellmModel
from minisweagent.models.litellm_response_model import LitellmResponseModel

print("DEPENDENCIES", {p: version(p) for p in ["mini-swe-agent", "litellm", "openai"]})
model_id = "gpt-4o-mini"
partial = "I inspected the test report. The failing case is"
complete = "Inspection complete. Continue with the recorded test failure."
submit = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

def probe(api, cut):
    requests = []
    is_chat = api == "chat"
    case = uuid.uuid4().hex
    work = Path(tempfile.mkdtemp(prefix="compact-proof-"))
    (work / "report.txt").write_text("FAILED integration case " + case)
    def reply(i):
        n = 9100 if i == 0 else 400
        used = 128 if i == 1 and cut else 32
        summary = partial if cut else complete
        args = json.dumps({"command": "cat report.txt" if i == 0 else submit})
        if is_chat:
            msg = {"role":"assistant", "content": None, "tool_calls":[{"type":"function","id":f"call_{i}","function":{"name":"bash","arguments":args}}]}
            if i == 1:
                msg = {"role":"assistant","content":summary}
            return {"object":"chat.completion","id":f"chatcmpl-{i}", "model":model_id, "created":1710000000,
                    "choices":[{"index":0,"message":msg,"finish_reason":("length" if cut else "stop") if i==1 else "tool_calls"}],
                    "usage":{"prompt_tokens":n,"completion_tokens":used,"total_tokens":n+used}}
        ended = "incomplete" if i == 1 and cut else "completed"
        item = {"id":f"fc_{i}","type":"function_call","status":"completed","call_id":f"call_{i}","name":"bash","arguments":args}
        if i == 1:
            item = {"id":"msg_1","type":"message","status":ended,"role":"assistant",
                    "content":[{"type":"output_text","text":summary,"annotations":[]}]}
        return {"object":"response","id":f"resp_{i}","created_at":1710000000,"model":model_id,"status":ended,
                "incomplete_details":{"reason":"max_output_tokens"} if ended=="incomplete" else None,
                "output":[item],"parallel_tool_calls":True,"tool_choice":"auto","tools":[],"temperature":1,"top_p":1,
                "usage":{"input_tokens":n,"output_tokens":used,"total_tokens":n+used,
                         "input_tokens_details":{"cached_tokens":0},"output_tokens_details":{"reasoning_tokens":0}}}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path,data))
            payload = json.dumps(reply(len(requests)-1)).encode()
            self.send_response(200)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1",0),Handler) as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            model = (LitellmModel if is_chat else LitellmResponseModel)(
                model_name="openai/"+model_id, context_window=10000, cost_tracking="ignore_errors",
                model_kwargs={"api_base":f"http://127.0.0.1:{server.server_port}/v1", "api_key":"offline",
                              ("max_tokens" if is_chat else "max_output_tokens"):128})
            agent = DefaultAgent(model,LocalEnvironment(cwd=str(work)),system_template="Use bash to inspect the test report.",
                                 instance_template="{{task}}",step_limit=4,cost_limit=0,output_path=work/"run.json")
            result = agent.run("Read report.txt and identify the failed integration case.")
        finally:
            server.shutdown()
            thread.join()
    path = "/v1/chat/completions" if is_chat else "/v1/responses"
    assert [p for p,_ in requests]==[path]*3, [p for p,_ in requests]
    payloads = [json.dumps(d["messages" if is_chat else "input"]) for _,d in requests]
    assert result["exit_status"] == "Submitted" and agent.n_calls == 3
    assert case not in payloads[0] and case in payloads[1]
    assert requests[1][1].get("tool_choice") == "none"
    assert 128 in [requests[1][1].get(k) for k in ("max_tokens","max_completion_tokens","max_output_tokens")]
    saved=json.loads((work/"run.json").read_text())
    assert case in json.dumps(saved["messages"])
    compactions=saved["info"]["context"]["n_compactions"]
    evidence={"api":api,"capped":cut,"observation_in_summary_request":case in payloads[1],
              "observation_in_next_request":case in payloads[2],"partial_in_next_request":partial in payloads[2],
              "complete_in_next_request":complete in payloads[2],"saved_observation":True,
              "n_compactions":compactions,"calls":agent.n_calls,"exit":result["exit_status"]}
    print("WIRE",json.dumps(evidence),flush=True)
    if not cut:
        assert complete in payloads[2] and case not in payloads[2] and compactions==1
        return True
    return case in payloads[2] and partial not in payloads[2] and compactions==0

failures = [api for api in ["chat","responses"] for cut in (False, True) if not probe(api,cut)]
print("TRUNCATION_FAILURES",failures)
assert failures==(["chat","responses"] if sys.argv[1:] == ["base"] else [])
