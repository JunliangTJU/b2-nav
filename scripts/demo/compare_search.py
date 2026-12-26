"""只读对照两种三站搜索的原始请求和实测里程碑，可附加往复叉车组。"""
import argparse
import json
import math
import re
from pathlib import Path


RUNS = Path(__file__).resolve().parents[2] / "outputs/runs/slam"
STAGES = ("first_match", "initial_ready", "confirmed", "total")
EPS = 1e-6


def rows(folder, name):
    with (folder / f"{name}.jsonl").open(encoding="utf-8") as src:
        return [json.loads(line) for line in src if line.strip()]


def end_time(row):
    return row.get("sim_time_end", row["sim_time"])


def accepted(row, stage):
    return (row.get("step") == 1 and row["stage"] == stage
            and row.get("decision") == "ACCEPT" and row.get("xy") is not None)


def three_frames(sync, index, stage):
    group = sync[max(0, index - 2):index + 1]
    return (len(group) == 3 and all(accepted(row, stage) for row in group)
            and all(a["rendering_frame"] < b["rendering_frame"] and end_time(a) < end_time(b)
                    for a, b in zip(group, group[1:])))


def snapshot(seconds, sync, sent, replies):
    """请求按发出时间计数，异步耗时只使用截止该时点的回包。"""
    now = seconds + EPS
    calls = [r for r in sync if r["sim_time"] <= now]
    streams = [r for r in sent if r["sim_time"] <= now]
    ended = [replies[r["seq"]] for r in streams
             if r["seq"] in replies and replies[r["seq"]]["sim_time"] <= now]
    plans = sum(r["stage"] == "instruction" for r in calls)
    sync_wall = [r["wall_s"] for r in calls if end_time(r) <= now and r.get("wall_s") is not None]
    stream_wall = [r["wall_s"] for r in ended if r.get("wall_s") is not None]
    first = [r["first_content_s"] for r in ended if r.get("first_content_s") is not None]
    missing = len(calls) + len(streams) - len(sync_wall) - len(stream_wall)
    return {
        "sim_s": round(seconds, 6),
        "all_calls": len(calls) + len(streams),
        "image_calls": len(calls) - plans + len(streams),
        "sync_calls": len(calls), "plan_calls": plans, "vision_calls": len(calls) - plans,
        "sse_calls": len(streams), "sse_board_calls": sum(r["event"] in ("plan", "request") for r in streams),
        "sse_sample_calls": sum(r["event"] == "sample" for r in streams),
        "sse_retries": sum(r.get("attempt", 1) > 1 for r in streams),
        "sync_errors": sum(r.get("decision") == "API_ERROR" for r in calls),
        "sse_errors": sum(r["event"] == "error" for r in ended),
        "sse_pending": len(streams) - len(ended),
        "missing_wall_count": missing,
        "request_wall_s": None if missing else round(sum(sync_wall) + sum(stream_wall), 6),
        "sync_wall_s": round(sum(sync_wall), 6) if len(sync_wall) == len(calls) else None,
        "sse_wall_s": round(sum(stream_wall), 6) if len(stream_wall) == len(streams) else None,
        "sse_first_content_mean_s": round(sum(first) / len(first), 6) if first else None,
        "backoff_s": round(sum(r.get("backoff_s", 0) for r in calls), 6),
    }


def summarize(tag):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
        raise ValueError("请输入实验 tag")
    folder = RUNS / tag
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    args = result["args"]
    check_file = folder / "check.json"
    check = json.loads(check_file.read_text(encoding="utf-8")) if check_file.exists() else {}
    if result["tag"] != tag or bool(args.get("panorama")) == bool(args.get("incremental")):
        raise ValueError(f"{tag} 的标签或搜索模式与记录不符")
    mode = "panorama" if args.get("panorama") else "incremental"
    sync, events, stream = (rows(folder, name) for name in ("vision", "events", mode))
    sent = [r for r in stream if r["event"] in ("request", "sample", "plan")]
    ends = [r for r in stream if r["event"] in ("reply", "choice", "error")]
    replies = {r["seq"]: r for r in ends}
    first = next((r for r in sync if accepted(r, "initial")), None)
    ready = next((i for i, r in enumerate(sync) if accepted(r, "initial") and r.get("initial_ready")), None)
    confirmations = [r for r in events if r["event"] == "confirmed"]
    confirmed = next((r for r in confirmations if r["step"] == 1), None)
    verification = next((i for i, r in enumerate(sync) if accepted(r, "verification")
                         and r.get("verification_ready")), None)
    seconds = result["sim_seconds"]
    completed = (result["ok"] is True and result["phase"] == "finish"
                 and [r["step"] for r in confirmations] == [1, 2, 3]
                 and any(r["event"] == "finish" and r["step"] == 3 for r in events))
    archived = check.get("checks", {})
    metrics = check.get("metrics", {})
    checks = {
        "three_station_plan": bool(sync) and sync[0]["stage"] == "instruction"
        and len(sync[0].get("steps", [])) == 3 and sync[0]["instruction"] == result["instruction"]
        and sum(r["stage"] == "instruction" for r in sync) == 1,
        "sync_ids": [r["call_id"] for r in sync] == list(range(1, len(sync) + 1)),
        "vision_events": [(r["call_id"], r["decision"]) for r in events if r["event"] == "vision"]
        == [(r["call_id"], r["decision"]) for r in sync if r["stage"] != "instruction"],
        "sse_ids": bool(sent) and [r["seq"] for r in sent] == list(range(1, len(sent) + 1)),
        "sse_paired": len(ends) == len(replies) == len(sent)
        and all(r["seq"] in replies and replies[r["seq"]]["sim_time"] >= r["sim_time"] for r in sent),
        "api": all((r.get("response") or {}).get("backend") == "api"
                   for r in sync + ends if r.get("decision") != "API_ERROR" and r.get("event") != "error"),
        "stream_transport": all(r["request"].get("panorama_stream") is True for r in sent)
        and any(r["event"] != "error" for r in ends)
        and all(r.get("transport") == "sse" and r.get("chunks", 0) > 1 for r in ends if r["event"] != "error"),
        "timing": all(0 <= r["sim_time"] <= end_time(r) <= seconds + EPS for r in sync + stream + events),
        "initial_three_frames": ready is not None and three_frames(sync, ready, "initial")
        and any(r["event"] == "selected" and r["step"] == 1
                and abs(r["sim_time"] - end_time(sync[ready])) <= EPS for r in events),
        "confirmed_three_frames": confirmed is not None and verification is not None
        and three_frames(sync, verification, "verification")
        and abs(confirmed["sim_time"] - end_time(sync[verification])) <= EPS,
        "check_identity": all(check.get(k) == result[k] for k in ("tag", "scene", "task")),
        "check_totals": metrics.get("api_calls") == len(sync)
        and math.isclose(metrics.get("api_wall_s", -1), sum(r["wall_s"] for r in sync), abs_tol=EPS)
        and math.isclose(metrics.get("sim_seconds", -1), seconds, abs_tol=EPS),
        "check_passed": check.get("ok") is True and not check.get("failed")
        and bool(archived) and all(v is True for v in archived.values()),
    }
    points = {
        "first_match": end_time(first) if first else None,
        "initial_ready": end_time(sync[ready]) if ready is not None else None,
        "confirmed": confirmed["sim_time"] if confirmed else None,
        "total": seconds,
    }
    stage_data = {key: snapshot(t, sync, sent, replies) if t is not None else None for key, t in points.items()}
    stage_data["total"]["wall_s"] = round(result["wall_s"], 6)
    stage_data["total"]["physical_path_m"] = metrics.get("physical_path_m")
    return {
        "tag": tag, "scene": result["scene"], "task": result["task"], "mode": mode,
        "instruction": result["instruction"], "shuttle": bool(args.get("shuttle")),
        "settings": {k: args.get(k) for k in ("samples", "control", "swap", "stationary", "expire_once",
                                             "omit_target", "budget", "max_views", "seconds")},
        "ppo_sha256": result["ppo"]["checkpoint_sha256"],
        "completed": completed, "check_present": check_file.exists(),
        "verified": completed and all(checks.values()), "checks": checks,
        "failed_checks": [name for name, ok in archived.items() if not ok],
        "confirmed_steps": [r["step"] for r in confirmations],
        **stage_data,
    }


def compare(base, candidate):
    same = {
        "same_scene": base["scene"] == candidate["scene"],
        "same_instruction": base["instruction"] == candidate["instruction"] and base["task"] == candidate["task"],
        "same_settings": base["settings"] == candidate["settings"],
        "same_forklift": base["shuttle"] == candidate["shuttle"],
        "same_ppo": bool(base["ppo_sha256"]) and base["ppo_sha256"] == candidate["ppo_sha256"],
    }
    out = {**same, "same_conditions": all(same.values()),
           "both_verified": base["verified"] and candidate["verified"]}
    for stage in STAGES:
        before, after = base[stage], candidate[stage]
        if (not before or not after or not same["same_scene"] or not same["same_instruction"]
                or (stage == "total" and not (base["completed"] and candidate["completed"]))):
            out[stage] = None
            continue
        delta = {}
        for name in ("sim_s", "all_calls", "image_calls", "sync_calls", "sse_calls",
                     "request_wall_s", "wall_s", "physical_path_m"):
            a, b = before.get(name), after.get(name)
            if a is not None and b is not None:
                delta[name + "_saved"] = round(a - b, 6)
                delta[name + "_improvement_pct"] = round(100 * (a - b) / a, 3) if a else None
        out[stage] = delta
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", metavar="BASE")
    parser.add_argument("inc", metavar="INC")
    parser.add_argument("shuttle", metavar="SHUTTLE", nargs="?")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        tags = {"base": args.base, "inc": args.inc, "shuttle": args.shuttle}
        runs = {name: summarize(tag) for name, tag in tags.items() if tag}
        for name, run in runs.items():
            if (run["mode"] == "panorama") != (name == "base") or run["shuttle"] != (name == "shuttle"):
                raise ValueError(f"{run['tag']} 的搜索模式或叉车变体与 {name.upper()} 不符")
        report = {
            "notes": [
                "各时点从仿真起点累计。first_match 为首站首次定位 ACCEPT，initial_ready 为首站首次三帧锁定，confirmed 为停车复核通过事件，total 含收尾时间。",
                "all_calls = plan_calls + vision_calls + sse_calls。计划仅计一次，SSE 含看板及重试，按请求计数。image_calls 排除指令计划。",
                "request_wall_s 累加网络请求耗时，异步调用可与行驶重叠。缺少耗时则为 null。total.wall_s 为实跑墙钟时间。",
                "改善率为相对基线的减少百分比。未完成时仅对照已达阶段，条件不同或未通过验收时仅作描述。",
            ],
            "runs": runs,
            "comparisons": {f"{key}_vs_base": compare(runs["base"], run)
                            for key, run in runs.items() if key != "base"},
        }
        data = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            try:
                with args.output.open("x", encoding="utf-8") as dst:
                    dst.write(data)
            except FileExistsError:
                if args.output.read_text(encoding="utf-8") != data:
                    raise ValueError(f"已存在不同内容，拒绝覆盖 {args.output}") from None
        print(data, end="")
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
