"""Sum usage from one run without printing images, prompts or credentials."""

import argparse
import json
from pathlib import Path


def summarize(run):
    root = Path(run) / "search"
    requests = root / "requests"
    if not root.is_dir():
        raise ValueError("Pass the directory containing search/, for example runs/first")
    counts = dict(
        calls=0,
        usage_receipts=0,
        missing_usage=0,
        input_tokens=0,
        cached_input_tokens=0,
        output_tokens=0,
        total_tokens=0,
    )
    for call in sorted(requests.glob("*")):
        if not call.is_dir():
            continue
        counts["calls"] += 1
        try:
            raw = json.loads((call / "response.json").read_text())
            usage = raw["usage"]
            inp = int(usage["input_tokens"] if "input_tokens" in usage else usage["prompt_tokens"])
            out = int(
                usage["output_tokens"] if "output_tokens" in usage else usage["completion_tokens"]
            )
            total = int(usage.get("total_tokens", inp + out))
            details = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
            cached = int(details.get("cached_tokens") or 0)
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            continue
        counts["usage_receipts"] += 1
        counts["input_tokens"] += inp
        counts["cached_input_tokens"] += cached
        counts["output_tokens"] += out
        counts["total_tokens"] += total
    result = root / "result.json"
    if result.is_file():
        n = json.loads(result.read_text()).get("number_of_astra_calls", 0)
        counts["calls"] = max(n, counts["calls"])
    counts["missing_usage"] = counts["calls"] - counts["usage_receipts"]
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    try:
        counts = summarize(args.run)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(counts, indent=2))
    if counts["missing_usage"]:
        print("Partial total. Some calls do not have usage receipts.")


if __name__ == "__main__":
    main()
