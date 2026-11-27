import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


def jsonl(path):
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected nonempty dataset with unique IDs")
    return rows


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


class Client:
    def __init__(self, role):
        self.provider = os.getenv(role + "_PROVIDER", "openai")
        default = (
            "https://api.anthropic.com/v1"
            if self.provider == "anthropic"
            else "https://api.openai.com/v1"
        )
        self.base = os.getenv(role + "_BASE_URL", default).rstrip("/")
        self.key = os.getenv(role + "_API_KEY") or os.getenv(
            self.provider.upper() + "_API_KEY"
        )
        self.model = os.environ[role + "_MODEL"]
        self.rates = [
            os.getenv(role + "_" + x + "_USD_PER_M") for x in ("INPUT", "OUTPUT")
        ]

    def call(self, instruction, data, limit, schema=None):
        user = json.dumps(data, ensure_ascii=False)
        headers = {"Content-Type": "application/json"}
        payload = dict(model=self.model, temperature=0, max_tokens=limit)
        if self.provider == "anthropic":
            headers.update(
                {"x-api-key": self.key or "", "anthropic-version": "2023-06-01"}
            )
            payload.update(
                system=instruction, messages=[{"role": "user", "content": user}]
            )
            route = "/messages"
            if schema:
                payload.update(
                    tools=[
                        {
                            "name": "submit_score",
                            "description": "Return the evaluation",
                            "input_schema": schema,
                        }
                    ],
                    tool_choice={"type": "tool", "name": "submit_score"},
                )
        elif self.provider == "openai":
            if self.key:
                headers["Authorization"] = "Bearer " + self.key
            payload["messages"] = [
                {"role": "system", "content": instruction},
                {"role": "user", "content": user},
            ]
            if schema:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "evaluation",
                        "strict": True,
                        "schema": schema,
                    },
                }
            route = "/chat/completions"
        elif self.provider == "llama-phi":
            # Apply Phi's role delimiters before decoding; the grammar constrains only the answer.
            prompt = f"<|system|>\n{instruction}<|end|>\n<|user|>\n{user}<|end|>\n<|assistant|>\n"
            payload = {
                "prompt": prompt,
                "n_predict": limit,
                "temperature": 0,
                "cache_prompt": True,
            }
            if schema:
                payload["json_schema"] = schema
            route = "/completion"
        else:
            raise ValueError("Supported providers: openai, anthropic, llama-phi")
        start = time.perf_counter()
        req = urllib.request.Request(
            self.base + route, data=json.dumps(payload).encode(), headers=headers
        )
        try:
            with urllib.request.urlopen(req, timeout=240) as response:
                body = json.load(response)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(
                f"{self.provider} {self.model}: HTTP {exc.code}: {detail}"
            ) from exc
        latency = time.perf_counter() - start
        u = body.get("usage", {})
        if self.provider == "anthropic":
            inp, out = u["input_tokens"], u["output_tokens"]
            text = (
                json.dumps(
                    next(x["input"] for x in body["content"] if x["type"] == "tool_use")
                )
                if schema
                else "".join(x["text"] for x in body["content"] if x["type"] == "text")
            )
        elif self.provider == "llama-phi":
            inp, out = body["tokens_evaluated"], body["tokens_predicted"]
            text = body["content"]
        else:
            inp, out = u["prompt_tokens"], u["completion_tokens"]
            text = body["choices"][0]["message"]["content"]
        cost = (
            None
            if None in self.rates
            else (inp * float(self.rates[0]) + out * float(self.rates[1])) / 1e6
        )
        return text, dict(
            input_tokens=inp, output_tokens=out, seconds=round(latency, 4), usd=cost
        )


def parallel(fn, items, workers):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))


def generate(config, cases, prompt, workers):
    client = Client("GEN")

    def one(case):
        text, usage = client.call(
            prompt, {"input": case["input"]}, config["max_tokens"]
        )
        return dict(id=case["id"], output=text.strip(), generation=usage)

    return dict(
        model=client.model,
        dataset_hash=digest(cases),
        prompt_hash=digest(prompt),
        rows=parallel(one, cases, workers),
    )
