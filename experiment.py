"""Prepare label-free requests or evaluate one condition on a chat-completions server."""
import argparse
import base64
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from urllib.request import Request, urlopen

from release_data import LABELS, ROOT, records

VISUALS = ("V_full", "V_key", "V_sham", "V_equal_area")
BANKS = ("DA", "DV", "DS")
CONDITIONS = ["P-Q", "P-H", "P-R1", "P-R2", "P-R3", "P-R4", "P-R5", "P-R6",
              "V_full_DV_repeat", "V_full_DV_text_first", "V_full_DA_repeat", "V_full_DA_text_first",
              *VISUALS, *BANKS, *(v + "_" + b for v in VISUALS for b in BANKS)]
ALIASES = {"P-R3": "DV", "P-R4": "DA", "P-R5": "image_DV", "P-R6": "image_DA"}
CONTRACT = json.loads((ROOT / "metadata/json_contract.json").read_text("utf8"))["classification"]


def build_requests(args):
    prompts = json.loads((ROOT / "metadata/prompts.json").read_text("utf8"))
    caption_prompts = json.loads((ROOT / "metadata/caption_prompts.json").read_text("utf8"))
    condition = ALIASES.get(args.condition, args.condition)
    condition = condition.removesuffix("_text_first").removesuffix("_repeat")
    bank = "DV" if condition == "P-R2" else condition.split("_")[-1]
    captions = {}
    if bank in BANKS:
        folder = f"captions/D_V/{args.dv}" if bank == "DV" else f"captions/D_{bank[-1]}"
        if bank == "DV" and not args.dv:
            raise ValueError("Select the caption generator with --dv")
        captions = {c["image_sha256"]: c for c in records(folder + ".jsonl")}
    files = {f["image_sha256"]: f["filename"] for f in records("frames.jsonl")}
    for query in records("queries.jsonl"):
        qid, sha = query["id"], query["image_sha256"]
        holderless = condition == "P-H"
        question = prompts["holderless_prompt" if holderless else "classification_prompt"]
        question += "\n\n" + prompts["holderless_query_template" if holderless else "query_template"].format(**query)
        if args.strict_json:
            question += "\n\n" + CONTRACT["instruction"]
        parts = []
        messages = []
        visual = condition.removesuffix("_" + bank) if bank in BANKS else condition
        if visual in VISUALS:
            path = Path("datasets/regions") / qid / (visual + ".png")
        else:
            path = Path("datasets/frames") / files[sha]
        image = {"type": "image", "path": path.as_posix()}
        if condition in ("P-H", "P-R1") or visual in (*VISUALS, "image"):
            parts.append(image)
        if captions:
            caption = captions[sha]
            if caption["status"] != "ok":
                raise ValueError(f"Unusable caption for {qid}")
            if condition == "P-R2":
                messages = [{"role": "user", "content": [image, {"type":"text", "text":caption_prompts[caption["prompt_sha256"]]}]},
                            {"role": "assistant", "content": [{"type":"text", "text":caption.get("raw_json_output") or caption["raw_output"]}]}]
            else:
                parts.append({"type": "text", "text": "Description:\n" + caption["raw_output"]})
        if args.condition.endswith("_text_first"):
            parts.reverse()
        parts.append({"type": "text", "text": question})
        messages.append({"role": "user", "content": parts})
        yield {"id": qid, "condition": args.condition, "dv": args.dv if bank == "DV" else None,
               "strict_json": args.strict_json, "messages": messages}


@lru_cache(maxsize=1)
def frame_index():
    return {f["filename"]: f for f in records("frames.jsonl")}


@lru_cache(maxsize=1)
def region_index():
    return {r["query_id"]: r["variant_sha256"] for r in records("regions.jsonl")}


def checked_image(relative):
    path = ROOT / relative
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if path.parent == ROOT / "datasets/frames":
        reference = frame_index()[path.name]
        if digest != reference["image_sha256"]:
            from extract_frames import verify_frame
            verify_frame(path, reference, strict=False)
    elif digest != region_index()[path.parent.name][path.stem]:
        raise ValueError(f"Region image hash mismatch: {relative}")
    return payload


def wire_messages(messages):
    result = []
    for message in messages:
        parts = []
        for part in message["content"]:
            if part["type"] == "image":
                data = base64.b64encode(checked_image(part["path"])).decode("ascii")
                parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}})
            else:
                parts.append(part)
        result.append({"role": message["role"], "content": parts})
    return result


def parse_answer(raw):
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("Duplicate answer key")
        return dict(pairs)
    try:
        obj = json.loads(raw, object_pairs_hook=unique)
        if isinstance(obj, dict) and set(obj) == {"label"} and obj["label"] in LABELS:
            return obj["label"]
    except (ValueError, TypeError):
        pass
    return None


def predict(args, row):
    body = {"model": args.model, "messages": wire_messages(row["messages"]),
            "temperature": 0, "max_tokens": args.max_tokens}
    if args.strict_json:
        body["response_format"] = {"type": "json_schema", "json_schema": {
            "name": CONTRACT["name"], "strict": True, "schema": CONTRACT["schema"]}}
    headers = {"Content-Type": "application/json"}
    if os.environ.get("VLM_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["VLM_API_KEY"]
    req = Request(args.base_url.rstrip("/") + "/chat/completions",
                  data=json.dumps(body).encode(), headers=headers)
    with urlopen(req, timeout=args.timeout) as response:
        raw = json.load(response)["choices"][0]["message"]["content"]
    prediction = parse_answer(raw)
    result = {k:v for k,v in row.items() if k != "messages"}
    return dict(result, model=args.model, prediction=prediction, raw_output=raw,
                status="ok" if prediction is not None else "invalid_output")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "run-hf"])
    parser.add_argument("condition", choices=CONDITIONS)
    parser.add_argument("--dv", choices=sorted(p.stem for p in (ROOT / "metadata/captions/D_V").glob("*.jsonl")))
    parser.add_argument("--strict-json", action="store_true", help="Append the v2 instruction and use its response schema")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", help="Server model ID or local Qwen3-VL checkpoint directory")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action != "prepare" and not args.model:
        parser.error("run requires --model")
    requests = list(build_requests(args))
    reader = None
    if args.action == "run-hf":
        if args.strict_json:
            parser.error("The native Qwen reader uses the original prompt protocol")
        from mmasc.qwen_reader import QwenBackend
        reader = QwenBackend({"vlm_path": args.model, "pixel_budget": {'min_pixels': 65536, 'max_pixels': 262144}}, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as stream:
        for row in requests:
            if reader is not None:
                images = [p["path"] for m in row["messages"] for p in m["content"] if p["type"] == "image"]
                image_hash = hashlib.sha256(checked_image(images[0])).hexdigest() if images else None
                answer = reader.generate(row["messages"], image_hash, args.max_tokens)
                label = parse_answer(answer["raw_output"])
                result = {k:v for k,v in row.items() if k != "messages"}
                result.update(model=args.model, prediction=label, raw_output=answer["raw_output"],
                              status="ok" if label is not None else "invalid_output")
            elif args.action == "run":
                result = predict(args, row)
            else:
                result = row
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
    print(f"{len(requests)} {args.action} records in {args.output}")


if __name__ == "__main__":
    main()

