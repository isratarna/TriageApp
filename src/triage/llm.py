"""LLM calls with JSON-schema output.

Used by the end-to-end baseline (a system under evaluation) and by the simulation environment
(dialogue generator, simulated caregiver), which must be a different model family from the
systems evaluated (spec DATA 2). Neither API takes a seed (Claude Opus 5 also rejects
`temperature`), so reproducibility comes from the cache: a re-run replays the cached output.
No automatic fallback to another model is enabled: it would silently change the pinned model.

API documentation followed (protocol rule 4):
- Anthropic Messages API, Python SDK anthropic==1.5.0: `messages.create(model, max_tokens, system,
  messages, output_config={"format": {"type": "json_schema", "schema"}, "effort"})`; response
  `.model`, `.usage.input_tokens/.output_tokens`, `.stop_reason`, `._request_id`.
  [claude-api skill: python/claude-api/README.md "System Prompts", "Stop Reasons",
  "Response Helpers"; python/claude-api/tool-use.md "Structured Outputs > Raw Schema"]
- OpenAI Responses API, Python SDK openai==3.14.0: `responses.create(model, instructions, input,
  max_output_tokens, reasoning={"effort"}, text={"format": {"type": "json_schema", "name",
  "schema", "strict"}})`; response `.output_text`, `.model`, `.status`, `.incomplete_details`,
  `.usage.input_tokens/.output_tokens`.
  [openai/resources/responses/responses.py `Responses.create`; types/responses/response.py;
  types/responses/response_format_text_json_schema_config_param.py; types/shared_params/reasoning.py]
"""
import json

from .cache import cached_call

# USD per million (input, output) tokens. Anthropic: claude-api skill "Current Models" (cached
# 2026-06-24). OpenAI prices are not in its SDK: add them from the pricing page, else cost is None.
PRICES = {"claude-opus-5": (5.0, 25.0), "claude-sonnet-5": (2.0, 10.0), "claude-haiku-4-5": (1.0, 5.0)}


class LLMError(RuntimeError):
    pass


def _anthropic(req):
    import anthropic
    output_config = {"format": {"type": "json_schema", "schema": req["schema"]}}
    if req["effort"]:
        output_config["effort"] = req["effort"]
    r = anthropic.Anthropic().messages.create(
        model=req["model"], max_tokens=req["max_tokens"], system=req["system"],
        messages=[{"role": "user", "content": req["user"]}], output_config=output_config)
    if r.stop_reason != "end_turn":
        raise LLMError(f"stop_reason={r.stop_reason} (request {r._request_id})")
    text = next(b.text for b in r.content if b.type == "text")
    return text, r.model, r.usage.input_tokens, r.usage.output_tokens, r._request_id


def _openai(req):
    import openai
    kw = dict(model=req["model"], instructions=req["system"], input=req["user"],
              max_output_tokens=req["max_tokens"],
              text={"format": {"type": "json_schema", "name": "output", "schema": req["schema"], "strict": True}})
    if req["effort"]:
        kw["reasoning"] = {"effort": req["effort"]}
    r = openai.OpenAI().responses.create(**kw)
    if r.status != "completed":
        raise LLMError(f"status={r.status} {r.incomplete_details} (response {r.id})")
    return r.output_text, r.model, r.usage.input_tokens, r.usage.output_tokens, r.id


def complete_json(provider, model, system, user, schema, max_tokens=16000, effort=None, tag=None, offline=False):
    """(parsed JSON, call record). `tag` separates otherwise identical requests (e.g. a seed)."""
    req = {"provider": provider, "model": model, "system": system, "user": user, "schema": schema,
           "max_tokens": max_tokens, "effort": effort, "tag": tag}

    def call(req):
        text, version, n_in, n_out, request_id = {"anthropic": _anthropic, "openai": _openai}[provider](req)
        price = PRICES.get(model)
        return text, {"model": model, "model_version": version, "input_tokens": n_in, "output_tokens": n_out,
                      "cost_usd": price and (n_in * price[0] + n_out * price[1]) / 1e6,
                      "request_id": request_id, "context_truncated": False}

    record = cached_call(f"llm-{provider}", req, call, offline=offline)
    return json.loads(record["raw_output"]), record
