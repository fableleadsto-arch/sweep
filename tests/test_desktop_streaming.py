import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from sweep.desktop import local_stream


@pytest.mark.parametrize("available", [None, 1, 2, 3, 12, 128])
@pytest.mark.parametrize("profile", ["balanced", "efficient"])
def test_resource_budget_never_oversubscribes_available_cpus(monkeypatch, available, profile):
    monkeypatch.setattr(local_stream.os, "process_cpu_count", lambda: available, raising=False)
    limits = local_stream.resource_limits(profile)
    threads = limits["options"]["num_thread"]
    assert 1 <= threads <= max(1, (available or 1) - 1)
    assert threads <= (2 if profile == "efficient" else 4)
    assert limits["options"]["num_gpu"] == 0


def test_invalid_resource_budget_fails_before_opening_transport(monkeypatch):
    monkeypatch.setattr(local_stream.httpx, "AsyncClient", lambda **kwargs: pytest.fail("transport opened"))
    with pytest.raises(ValueError, match="Balanced or Quiet"):
        asyncio.run(local_stream.stream_chat(None, system="test", messages=[], json_mode=False,
                    on_preview=lambda _: None, resource_profile="unlimited"))


@pytest.mark.parametrize("text,expected", [
    ('{"mess', ''),
    ('{"message":"Hello', 'Hello'),
    ('{"message":"Line\\nnext\\', 'Line\nnext'),
    ('{"message":"Hello","proposal":{"capability":"computer.command"', 'Hello'),
    ('{"message":"\\u0048i', 'Hi'),
    ('{"message":"\\ud83d', '?'),
    ('{"message":"\\ud83d\\ude00', '\U0001f600'),
])
def test_json_preview_never_shows_control_fields_or_broken_escapes(text, expected):
    assert local_stream.preview_text(text, True) == expected


class Chunks(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk


def run_stream(monkeypatch, chunks, headers=None, *, json_mode=True):
    sent, previews = [], []
    real_client = httpx.AsyncClient
    def reply(request):
        assert request.url.path == '/api/chat'
        sent.append(json.loads(request.content))
        return httpx.Response(200, stream=Chunks(chunks), headers=headers)
    def client(**kwargs):
        assert kwargs['trust_env'] is False and kwargs['follow_redirects'] is False
        return real_client(**kwargs, transport=httpx.MockTransport(reply))
    monkeypatch.setattr(local_stream.httpx, 'AsyncClient', client)
    settings = SimpleNamespace(ollama_model='downloaded:latest', ollama_base_url='http://127.0.0.1:11434',
                               request_timeout_seconds=30)
    answer = asyncio.run(local_stream.stream_chat(settings, system='system',
        messages=[{'role': 'user', 'content': 'hello'}], json_mode=json_mode, on_preview=previews.append))
    return answer, previews, sent


def test_split_stream_produces_previews_then_complete_answer(monkeypatch):
    chunks = [json.dumps({'message': {'content': '{"message":"Hel'}, 'done': False}).encode() + b'\n',
              json.dumps({'message': {'content': 'lo"}'}, 'done': True, 'eval_count': 4}).encode() + b'\n']
    wire = b''.join(chunks)
    answer, previews, sent = run_stream(monkeypatch, [wire[:9], wire[9:20], wire[20:]])
    assert answer.parsed == {'message': 'Hello'}
    assert previews[-1] == 'Hello'
    assert answer.completion_tokens == 4
    assert sent[0]['think'] is False and sent[0]['stream'] is True
    assert sent[0]['options']['num_predict'] == 600
    assert sent[0]['options']['num_ctx'] == 4096
    assert sent[0]['keep_alive'] == '2m'
    assert sent[0]['messages'] == [{'role': 'system', 'content': 'system'}, {'role': 'user', 'content': 'hello'}]
    assert 'prompt' not in sent[0]


@pytest.mark.parametrize('body', [
    b'{"message":{"content":"partial"},"done":false}\n',
    b'{"error":"engine stopped"}\n',
    b'[]\n',
    b'{"message":{"content":123},"done":true}\n',
    b'{"message":{"content":""},"done":true}\n',
    b'{"message":"wrong type","done":true}\n',
])
def test_incomplete_or_invalid_stream_never_claims_success(monkeypatch, body):
    with pytest.raises(ValueError):
        run_stream(monkeypatch, [body])


def test_stream_response_has_a_byte_limit(monkeypatch):
    monkeypatch.setattr(local_stream, 'MAX_RESPONSE_BYTES', 16)
    with pytest.raises(ValueError, match='size limit'):
        run_stream(monkeypatch, [b'x' * 17])


def test_truncated_response_keeps_answer_but_discards_proposals(monkeypatch):
    body = json.dumps({'message': {'content': '{"message":"A partial answer", "proposal":'},
                       'done': True, 'done_reason': 'length'}).encode() + b'\n'
    answer, previews, _ = run_stream(monkeypatch, [body])
    assert answer.parsed['incomplete'] is True
    assert 'A partial answer' in answer.parsed['message']
    assert 'proposal' not in answer.parsed
    assert previews[-1] == 'A partial answer'


def test_plain_truncated_response_flags_limit_in_final_preview_and_result(monkeypatch):
    body = json.dumps({'message': {'content': 'Here is the start of the explanation'},
                       'done': True, 'done_reason': 'length'}).encode() + b'\n'
    answer, previews, sent = run_stream(monkeypatch, [body], json_mode=False)
    assert answer.text.startswith('Here is the start of the explanation')
    assert answer.text.endswith('This answer is incomplete. Ask me to continue.')
    assert answer.parsed == {'incomplete': True}
    assert previews[-1] == answer.text
    assert 'format' not in sent[0]


def test_plain_complete_response_has_no_truncation_notice(monkeypatch):
    body = b'{"message":{"content":"A complete answer."},"done":true,"done_reason":"stop"}\n'
    answer, previews, _ = run_stream(monkeypatch, [body], json_mode=False)
    assert answer.text == 'A complete answer.'
    assert answer.parsed == {}
    assert previews[-1] == answer.text


def test_first_small_packet_is_visible_before_server_sends_next_token(monkeypatch):
    """A 1 KB transport buffer used to hold several valid token packets."""
    previews = []
    class LiveTokens(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"message":{"content":"First"},"done":false}\n'
            assert previews == ['First'], 'The first token was buffered by the client'
            yield b'{"message":{"content":" answer"},"done":true}\n'
    real_client = httpx.AsyncClient
    def client(**kwargs):
        return real_client(**kwargs, transport=httpx.MockTransport(
            lambda request: httpx.Response(200, stream=LiveTokens())))
    monkeypatch.setattr(local_stream.httpx, 'AsyncClient', client)
    settings = SimpleNamespace(ollama_model='downloaded:latest', ollama_base_url='http://127.0.0.1:11434',
                               request_timeout_seconds=30)
    answer = asyncio.run(local_stream.stream_chat(settings, system='system', messages=[],
        json_mode=False, on_preview=previews.append))
    assert answer.text == 'First answer'
    assert previews[-1] == 'First answer'


def test_hidden_reasoning_is_not_a_visible_answer(monkeypatch):
    chunks = [b'{"message":{"thinking":"internal reasoning","content":""},"done":false}\n',
              b'{"message":{"content":"{\\"message\\":\\"Hello\\"}"},"done":true}\n']
    answer, previews, _ = run_stream(monkeypatch, chunks)
    assert answer.parsed == {'message': 'Hello'}
    assert previews == ['Hello']


def test_stream_records_engine_and_first_visible_text_timings(monkeypatch):
    final = {'message': {'content': 'Hello'}, 'done': True,
             'load_duration': 2_000_000_000, 'prompt_eval_duration': 500_000_000,
             'eval_duration': 125_000_000, 'total_duration': 2_625_000_000,
             'private_field': 'must not become telemetry'}
    answer, _, _ = run_stream(monkeypatch, [json.dumps(final).encode() + b'\n'], json_mode=False)
    assert answer.timings['model_load_s'] == 2
    assert answer.timings['prompt_eval_s'] == .5
    assert answer.timings['generation_s'] == .125
    assert answer.timings['engine_total_s'] == 2.625
    assert 0 <= answer.timings['first_preview_s'] <= answer.timings['stream_s']
    assert 'private_field' not in answer.timings


@pytest.mark.parametrize('value', [True, -1, '100', None, float('nan'), float('inf'),
                                  3_600_000_000_001, {'private': 'data'}])
def test_untrusted_timing_values_do_not_leak_or_corrupt_saved_results(monkeypatch, value):
    final = {'message': {'content': 'Hello'}, 'done': True, 'load_duration': value}
    answer, _, _ = run_stream(monkeypatch, [json.dumps(final).encode() + b'\n'], json_mode=False)
    assert 'model_load_s' not in answer.timings
    json.dumps(answer.timings, allow_nan=False)
