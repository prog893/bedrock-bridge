#!/usr/bin/env python3
"""Probe one Bedrock model ID for everything the bridge needs to know about it.

Calls Bedrock directly (no bridge, no Claude Code) and prints a report:

  1. Control plane: the call preflight makes (GetInferenceProfile or
     GetFoundationModel), the catalog listings, input modalities.
  2. Quotas: the model's per-minute and per-day Service Quotas in the
     region, applied value next to the AWS default. An applied 0 throttles
     every call.
  3. Bridge tables: the model's current entries in context_windows.py and
     translate.py.
  4. Converse: text at a small and a large maxTokens (reasoning models can
     spend a small budget before answering), system prompt, tool use and a
     tool-result round trip, temperature / topP / stopSequences, each
     reasoning_effort level plus "none" and an invalid value, an image in the
     user turn and inside a toolResult.
  5. ConverseStream: event order, which blocks get a contentBlockStart, the
     first delta of each block (leading space), signatures, stop reason.

Stops after the first Converse call when it fails, since every later call
fails the same way.

Usage:
    probe_model.py <model_id> [--region REGION]

Examples:
    probe_model.py global.zai.glm-5.3
    probe_model.py moonshotai.kimi-k2.5 --region ap-northeast-1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import ClientError

from bedrock_bridge.cli import is_inference_profile
from bedrock_bridge.context_windows import context_window
from bedrock_bridge.translate import (
    _EFFORT_BY_MODEL,
    _EFFORT_DISCARDED_ON_CONVERSE,
    _EFFORT_LEVELS,
    _PROFILE_PREFIX,
    _UNSUPPORTED_INFERENCE_FIELDS,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests" / "manual"))
from compat_matrix import SCREENSHOT_TOOL, WEATHER_TOOL, make_png  # noqa: E402

MAX_TOKENS = 8192
INVALID_EFFORT = "bridge-probe-invalid"


def _err(e: Exception) -> str:
    if isinstance(e, ClientError):
        msg = f"{e.response['Error']['Code']}: {e.response['Error']['Message']}"
    else:
        msg = f"{type(e).__name__}: {e}"
    return " ".join(msg.split()).replace("|", "/")[:300]


def _user(text: str) -> list[dict]:
    return [{"role": "user", "content": [{"text": text}]}]


def control_plane(bedrock: Any, model_id: str, base_id: str) -> str | None:
    """Print the control-plane section; return the model's display name."""
    print("## Control plane\n")
    if is_inference_profile(model_id):
        listed = [
            p["inferenceProfileId"]
            for page in bedrock.get_paginator("list_inference_profiles").paginate()
            for p in page["inferenceProfileSummaries"]
        ]
        print(f"- ListInferenceProfiles lists {model_id}: {model_id in listed}")
        try:
            prof = bedrock.get_inference_profile(inferenceProfileIdentifier=model_id)
            regions = sorted({m["modelArn"].split(":")[3] or "any (global)" for m in prof.get("models", [])})
            print(f"- GetInferenceProfile (preflight): OK, status {prof.get('status')}, routes to {', '.join(regions)}")
        except Exception as e:
            print(f"- GetInferenceProfile (preflight): FAIL {_err(e)}")
    listed_fm = {m["modelId"] for m in bedrock.list_foundation_models()["modelSummaries"]}
    print(f"- ListFoundationModels lists {base_id}: {base_id in listed_fm}")
    try:
        fm = bedrock.get_foundation_model(modelIdentifier=base_id)["modelDetails"]
        label = "GetFoundationModel" + ("" if is_inference_profile(model_id) else " (preflight)")
        print(
            f"- {label}: OK, input {fm.get('inputModalities')}, output {fm.get('outputModalities')}, "
            f"inference types {fm.get('inferenceTypesSupported')}, "
            f"lifecycle {fm.get('modelLifecycle', {}).get('status')}"
        )
    except Exception as e:
        print(f"- GetFoundationModel: FAIL {_err(e)}")
        fm = {}
    print()
    return fm.get("modelName")


def quotas(region: str, model_name: str | None) -> None:
    print("## Quotas\n")
    if not model_name:
        print("- skipped: GetFoundationModel gave no model name to match quota names against\n")
        return
    sq = boto3.client("service-quotas", region_name=region)

    def matching(op: str) -> dict[str, dict]:
        out = {}
        for page in sq.get_paginator(op).paginate(ServiceCode="bedrock"):
            for q in page["Quotas"]:
                name = q["QuotaName"]
                if name.lower().endswith(" " + model_name.lower()) and (" per minute " in name or " per day " in name):
                    out[q["QuotaCode"]] = q
        return out

    try:
        applied, default = matching("list_service_quotas"), matching("list_aws_default_service_quotas")
    except Exception as e:
        print(f"- FAIL {_err(e)}\n")
        return
    if not applied and not default:
        print(f"- no quota name ends with {model_name!r}\n")
        return
    print("| quota | applied | AWS default |")
    print("|---|---|---|")
    for code in sorted(applied.keys() | default.keys(), key=lambda c: (applied.get(c) or default[c])["QuotaName"]):
        q = applied.get(code) or default[code]
        a = f"{applied[code]['Value']:,.0f}" if "Value" in applied.get(code, {}) else "?"
        d = f"{default[code]['Value']:,.0f}" if "Value" in default.get(code, {}) else "?"
        print(f"| {q['QuotaName']} ({code}) | {a} | {d} |")
    print()


def bridge_tables(base_id: str) -> None:
    print("## Bridge tables\n")
    print(f"- context_windows.CONTEXT_WINDOWS: {context_window(base_id)}")
    print(f"- translate._EFFORT_BY_MODEL: {_EFFORT_BY_MODEL.get(base_id)}")
    print(f"- translate._EFFORT_DISCARDED_ON_CONVERSE: {base_id in _EFFORT_DISCARDED_ON_CONVERSE}")
    unsupported = _UNSUPPORTED_INFERENCE_FIELDS.get(base_id)
    print(f"- translate._UNSUPPORTED_INFERENCE_FIELDS: {sorted(unsupported) if unsupported else None}")
    print()


def converse(rt: Any, model_id: str, label: str, **kw: Any) -> dict | None:
    kw.setdefault("inferenceConfig", {"maxTokens": MAX_TOKENS})
    t = time.monotonic()
    try:
        r = rt.converse(modelId=model_id, **kw)
    except Exception as e:
        print(f"| {label} | FAIL | | | {_err(e)} |")
        return None
    blocks = r["output"]["message"]["content"]
    kinds = ",".join(next(iter(b)) for b in blocks)
    text = " ".join(b["text"] for b in blocks if "text" in b).strip().replace("\n", " ").replace("|", "/")
    u = r["usage"]
    print(
        f"| {label} | OK {time.monotonic() - t:.1f}s | {r['stopReason']} | "
        f"in {u['inputTokens']} out {u['outputTokens']} | {kinds}: {text[:80]!r} |"
    )
    return r


def converse_probes(rt: Any, model_id: str) -> bool:
    print("## Converse\n")
    print(f"maxTokens {MAX_TOKENS} unless noted.\n")
    print("| probe | result | stop | usage | blocks: text |")
    print("|---|---|---|---|---|")
    if converse(rt, model_id, "text", messages=_user("Reply with exactly: PONG")) is None:
        print("\nThe first call failed; skipping the rest.")
        return False
    converse(rt, model_id, "text, maxTokens 32", messages=_user("Reply with exactly: PONG"),
             inferenceConfig={"maxTokens": 32})  # fmt: skip
    converse(rt, model_id, "system prompt", messages=_user("What is your name?"),
             system=[{"text": "Your name is Probe. Answer in one word."}])  # fmt: skip
    tool_q = _user("What's the weather in Tokyo? Use the get_weather tool.")
    r = converse(rt, model_id, "tool_use", messages=tool_q, toolConfig={"tools": [WEATHER_TOOL]})
    tool_use = next((b["toolUse"] for b in r["output"]["message"]["content"] if "toolUse" in b), None) if r else None
    if tool_use:
        print(f"| tool_use block | {json.dumps(tool_use)[:200]} | | | |")
        history = tool_q + [
            r["output"]["message"],
            {"role": "user", "content": [{"toolResult": {"toolUseId": tool_use["toolUseId"],
                                                          "content": [{"text": "18C, cloudy"}]}}]},
        ]  # fmt: skip
        converse(rt, model_id, "tool_result round trip", messages=history, toolConfig={"tools": [WEATHER_TOOL]})
    for field, value in (("temperature", 0.5), ("topP", 0.9), ("stopSequences", ["STOP"])):
        converse(rt, model_id, field, messages=_user("say hi"),
                 inferenceConfig={"maxTokens": MAX_TOKENS, field: value})  # fmt: skip
    for level in (*_EFFORT_LEVELS, "none", INVALID_EFFORT):
        converse(rt, model_id, f"reasoning_effort {level}",
                 messages=_user("How many primes are below 200? Answer with the number only."),
                 additionalModelRequestFields={"reasoning_effort": level})  # fmt: skip
    png = {"image": {"format": "png", "source": {"bytes": make_png()}}}
    converse(rt, model_id, "image in user turn",
             messages=[{"role": "user", "content": [{"text": "What color is this image?"}, png]}])  # fmt: skip
    converse(rt, model_id, "image in toolResult", toolConfig={"tools": [SCREENSHOT_TOOL]}, messages=[
        {"role": "user", "content": [{"text": "screenshot please"}]},
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "t1", "name": "screenshot", "input": {}}}]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "t1",
                                                     "content": [{"text": "here it is:"}, png]}}]},
    ])  # fmt: skip
    print(
        f"\nAn accepted {INVALID_EFFORT!r} means the model does not validate reasoning_effort: compare the "
        "outputTokens across levels to see whether it uses the value or discards it."
    )
    print()
    return True


def stream_probe(rt: Any, model_id: str) -> None:
    print("## ConverseStream\n")
    try:
        r = rt.converse_stream(
            modelId=model_id,
            messages=_user("Think briefly, then say hello in five words."),
            inferenceConfig={"maxTokens": MAX_TOKENS},
        )
        events: list[str] = []
        first_delta: dict[int, str] = {}
        signature = False
        for ev in r["stream"]:
            kind = next(iter(ev))
            body = ev[kind]
            if kind == "contentBlockStart":
                tag = f"contentBlockStart[{body['contentBlockIndex']}] {json.dumps(body['start'])[:80]}"
            elif kind == "contentBlockDelta":
                idx, delta = body["contentBlockIndex"], body["delta"]
                dkind = next(iter(delta))
                if dkind == "reasoningContent" and "signature" in delta[dkind]:
                    signature = True
                first_delta.setdefault(idx, json.dumps(delta)[:120])
                tag = f"contentBlockDelta[{idx}] {dkind}"
            elif kind == "contentBlockStop":
                tag = f"contentBlockStop[{body['contentBlockIndex']}]"
            elif kind == "messageStop":
                tag = f"messageStop {body.get('stopReason')}"
            elif kind == "metadata":
                tag = f"metadata usage {body.get('usage')}"
            else:
                tag = kind
            if not events or events[-1] != tag:
                events.append(tag)
    except Exception as e:
        print(f"- FAIL {_err(e)}\n")
        return
    print("Events (consecutive repeats collapsed):\n")
    for tag in events:
        print(f"- {tag}")
    print("\nFirst delta per block (a leading space shows here):\n")
    for idx, delta in sorted(first_delta.items()):
        print(f"- [{idx}] {delta}")
    print(f"\nSignature in reasoningContent deltas: {signature}\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model_id")
    p.add_argument("--region", default="ap-northeast-1")
    args = p.parse_args()
    base_id = _PROFILE_PREFIX.sub("", args.model_id)

    print(f"# {args.model_id} in {args.region}\n")
    model_name = control_plane(boto3.client("bedrock", region_name=args.region), args.model_id, base_id)
    quotas(args.region, model_name)
    bridge_tables(base_id)
    rt = boto3.client("bedrock-runtime", region_name=args.region)
    if not converse_probes(rt, args.model_id):
        sys.exit(1)
    stream_probe(rt, args.model_id)


if __name__ == "__main__":
    main()
