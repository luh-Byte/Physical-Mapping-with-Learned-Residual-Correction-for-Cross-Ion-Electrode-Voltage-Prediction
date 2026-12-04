#!/usr/bin/env python3
"""
下载 Materials Project 的 insertion_electrodes 数据，用于可复现的本地分析。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import pandas as pd
from mp_api.client import MPRester
from rich.progress import track


DEFAULT_PRIORITY_FIELDS = [
    # 这组字段是首轮 EDA 和后续电池性质建模最关心的核心字段。
    # 脚本会优先请求它们，再和当前 mp-api 实际暴露的字段做兼容处理。
    "battery_id",
    "battery_formula",
    "framework",
    "working_ion",
    "nelements",
    "formula_charge",
    "formula_discharge",
    "average_voltage",
    "max_voltage_step",
    "num_steps",
    "capacity_grav",
    "capacity_vol",
    "energy_grav",
    "energy_vol",
    "max_delta_volume",
    "stability_charge",
    "stability_discharge",
]


def load_env_file(path: Path) -> None:
    """
    从 .env 读取环境变量，但不覆盖当前 shell 已经设置的值。

    支持常见的 `KEY=value` 和 `export KEY=value` 写法；引号会被去掉。
    """
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def clear_previous_per_id_jsonl(raw_by_id_dir: Path) -> int:
    """清理上一次下载留下的按 ID 拆分 JSONL，避免 append 模式产生重复记录。"""
    removed = 0
    for path in raw_by_id_dir.glob("*.jsonl"):
        path.unlink()
        removed += 1
    return removed


def parse_args() -> argparse.Namespace:
    """解析命令行参数，控制下载行为和输出布局。"""
    parser = argparse.ArgumentParser(
        description="下载 Materials Project 的完整 materials.insertion_electrodes 数据集。",
    )
    parser.add_argument("--batch-size", type=int, default=500, help="API 拉取时使用的批大小。")
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=0.2,
        help="重试之间以及策略回退之间的等待时间（秒）。",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="可恢复 API 请求的最大重试次数。",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=".",
        help="输出根目录（其下会创建 data/raw、data/processed、data/meta）。",
    )
    parser.add_argument(
        "--raw-by-id-dir-name",
        type=str,
        default="insertion_electrodes_raw_by_id",
        help="data/raw 下按 ID 拆分的 raw JSONL 目录名。",
    )
    return parser.parse_args()


def retry_call(fn: Callable[[], Any], max_retries: int, sleep_seconds: float) -> Any:
    """
    对可恢复的 API 调用进行带指数退避的重试。

    这里故意把接口做得很窄：调用方传入一个无参数函数，
    代表一次具体 API 操作。TypeError 会立刻原样抛出，
    因为它通常意味着我们对当前 mp-api 版本的函数签名判断错了，
    而不是遇到了临时性的网络或服务端波动。
    """
    last_error: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except TypeError:
            raise
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt == max_retries:
                break
            backoff = sleep_seconds * (2 ** (attempt - 1))
            print(f"[retry {attempt}/{max_retries}] {exc}; sleep {backoff:.2f}s")
            time.sleep(backoff)
    if last_error is None:
        raise RuntimeError("retry_call 失败，但没有捕获到明确错误信息")
    raise last_error


def to_serializable(value: Any) -> Any:
    """
    把 API 返回对象递归转换成可安全写入 JSON 的 Python 基本类型。

    Materials Project 文档里可能混有 pydantic 模型、枚举、时间对象、
    嵌套列表/字典等，json.dumps 不能保证直接序列化成功。
    这个辅助函数负责把这些值统一规整，避免下载到一半因为某个字段
    无法序列化而中断。
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (datetime,)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_serializable(v) for v in value]
    if hasattr(value, "model_dump"):
        return to_serializable(value.model_dump())
    if hasattr(value, "dict"):
        return to_serializable(value.dict())
    if hasattr(value, "__dict__"):
        return to_serializable(vars(value))
    return str(value)


def doc_to_dict(doc: Any) -> Dict[str, Any]:
    """
    把 mp-api 返回的单条文档转换成普通字典。

    不同版本的 mp-api / pydantic 可能分别提供 model_dump() 或 dict()。
    这里优先尝试两者；如果都不可用，再退化成尽力可表示的字典，
    尽量避免因为对象类型差异而崩溃。
    """
    if hasattr(doc, "model_dump"):
        dumped = doc.model_dump()
    elif hasattr(doc, "dict"):
        dumped = doc.dict()
    elif isinstance(doc, dict):
        dumped = doc
    else:
        dumped = {"value": str(doc)}
    serialized = to_serializable(dumped)
    if isinstance(serialized, dict):
        return serialized
    return {"value": serialized}


def flatten_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    把单条原始文档压平成适合 pandas 分析的单层表结构。

    处理策略：
    - 顶层标量字段直接保留
    - 一层嵌套字典展开成 `a.b` 这种列名
    - 列表和更深层嵌套结构保留为 JSON 字符串

    这样既能方便分析，又能避免把 schema 过度展开成大量难读列。
    """
    flat: Dict[str, Any] = {}
    for key, value in record.items():
        if isinstance(value, dict):
            for sub_key, sub_val in value.items():
                col = f"{key}.{sub_key}"
                if isinstance(sub_val, (dict, list, tuple, set)):
                    flat[col] = json.dumps(to_serializable(sub_val), ensure_ascii=False)
                else:
                    flat[col] = sub_val
        elif isinstance(value, (list, tuple, set)):
            flat[key] = json.dumps(to_serializable(value), ensure_ascii=False)
        else:
            flat[key] = value
    return flat


def resolve_search_fields(available_fields: List[str]) -> Tuple[List[str], List[str], List[str]]:
    """
    把我们想要的字段和 endpoint 当前实际可用字段做一次对齐。

    返回值含义：
    - requested: 我们希望用于 EDA / 建模的目标字段
    - effective: 这次真正会向 API 请求的字段
    - dropped: 目标字段里当前 API 版本并不存在的字段

    这里会故意把其余 available_fields 也补进最终请求列表，
    这样 raw / flat 输出会尽量完整，同时也能明确记录哪些优先字段没命中。
    """
    requested = list(DEFAULT_PRIORITY_FIELDS)
    if not available_fields:
        return requested, requested, []
    available_set = set(available_fields)
    dropped = [f for f in requested if f not in available_set]
    effective = [f for f in requested if f in available_set]
    # 把当前 API 报告的其余字段也加进请求列表，尽量保留更完整的原始信息。
    for field in available_fields:
        if field not in effective:
            effective.append(field)
    return requested, effective, dropped


def fetch_all_docs(
    endpoint: Any,
    fields: List[str],
    batch_size: int,
    max_retries: int,
    sleep_seconds: float,
) -> Tuple[Iterable[Any], Dict[str, Any], List[str]]:
    """
    用兼容不同 mp-api 版本的方式拉取完整 insertion_electrodes 数据。

    不同版本的 mp-api 可能接受不同的 search 参数签名，
    所以这里按“从更具体到更保守”的顺序尝试：
    1. fields + chunk_size + num_chunks=None
    2. fields + num_chunks=None
    3. 只传 fields

    返回值包括：
    - 实际可迭代的数据结果
    - 最终成功的 kwargs
    - 之前失败策略的错误信息，后续会写入 meta 方便排查
    """
    candidate_kwargs: List[Dict[str, Any]] = []
    base: Dict[str, Any] = {}
    if fields:
        base["fields"] = fields
    candidate_kwargs.append({**base, "chunk_size": batch_size, "num_chunks": None})
    candidate_kwargs.append({**base, "num_chunks": None})
    candidate_kwargs.append(base)

    errors: List[str] = []
    for kwargs in candidate_kwargs:
        try:
            docs = retry_call(lambda: endpoint.search(**kwargs), max_retries, sleep_seconds)
            return docs, kwargs, errors
        except TypeError as exc:
            errors.append(f"TypeError with kwargs={kwargs}: {exc}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Exception with kwargs={kwargs}: {exc}")
        time.sleep(sleep_seconds)
    raise RuntimeError("使用已尝试策略仍无法获取 insertion_electrodes 数据: " + " | ".join(errors))


def build_modeling_view(df: pd.DataFrame) -> pd.DataFrame:
    """
    从更大的 flat 表里构建一个轻量建模视图。

    这里刻意不做复杂特征工程，只保留：
    - 尽量稳定的样本唯一标识
    - 适合分组和切分的化学字段
    - 主要回归标签候选列

    目标是先形成一张适合后续建模衔接的干净表，
    避免过早写死不可逆的数据处理假设。
    """
    sample_id_candidates = ["battery_id", "material_id", "id", "_id"]
    sample_id_col = next((c for c in sample_id_candidates if c in df.columns), None)

    keep_cols = [
        sample_id_col,
        "working_ion",
        "framework",
        "formula_charge",
        "formula_discharge",
        "average_voltage",
        "max_voltage_step",
        "num_steps",
        "capacity_grav",
        "capacity_vol",
        "energy_grav",
        "energy_vol",
        "max_delta_volume",
        "stability_charge",
        "stability_discharge",
    ]
    keep_cols = [c for c in keep_cols if c is not None and c in df.columns]
    out = df[keep_cols].copy()

    if sample_id_col and sample_id_col in out.columns:
        out = out.rename(columns={sample_id_col: "sample_id"})

    if "working_ion" in out.columns:
        out["group_key_working_ion"] = out["working_ion"].astype("string")
    if "framework" in out.columns:
        out["group_key_framework"] = out["framework"].astype("string")
    if "formula_charge" in out.columns:
        out["group_key_formula_charge"] = out["formula_charge"].astype("string")
    if "formula_discharge" in out.columns:
        out["group_key_formula_discharge"] = out["formula_discharge"].astype("string")
    return out


def resolve_record_id(record: Dict[str, Any]) -> Tuple[str, str]:
    """
    为“按 ID 拆分的 raw 文件”挑选当前记录最合适的唯一标识。

    优先顺序：
    1. battery_id
    2. material_id
    3. id
    4. _id

    如果这些字段都不存在，就基于整条记录内容生成稳定的 SHA1，
    保证每条文档仍然可以落到确定性的文件路径中。
    """
    for key in ["battery_id", "material_id", "id", "_id"]:
        value = record.get(key)
        if value is not None and str(value).strip():
            return key, str(value).strip()
    payload = json.dumps(record, sort_keys=True, ensure_ascii=False)
    fallback = hashlib.sha1(payload.encode("utf-8")).hexdigest()
    return "generated_sha1", fallback


def sanitize_filename_component(value: str) -> str:
    """把标识符清洗成适合常见文件系统使用的文件名片段。"""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return cleaned or "unknown"


def per_id_raw_path(raw_by_id_dir: Path, record_id: str) -> Path:
    """根据解析出的记录 ID，生成对应的按 ID 拆分 raw 文件路径。"""
    safe_id = sanitize_filename_component(record_id)
    return raw_by_id_dir / f"{safe_id}.jsonl"


def main() -> None:
    """
    执行完整的下载流程。

    高层步骤如下：
    1. 校验运行参数
    2. 创建输出目录
    3. 连接 Materials Project
    4. 记录数据库版本和可用字段
    5. 下载完整 insertion_electrodes 数据
    6. 同时保存：
       - 一份完整 raw JSONL
       - 一份按解析后 ID 拆分的 raw JSONL 集合
       - 一份扁平化 parquet/csv 表
       - 一份轻量建模 parquet
       - 一份可复现实验所需的 meta JSON
    """
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    load_env_file(Path.cwd() / ".env")
    load_env_file(out_dir / ".env")
    api_key = os.environ.get("MP_API_KEY")
    if not api_key:
        raise EnvironmentError("未设置 MP_API_KEY，请先在 .env 或环境变量中配置后再运行。")

    raw_dir = out_dir / "data" / "raw"
    processed_dir = out_dir / "data" / "processed"
    meta_dir = out_dir / "data" / "meta"
    raw_by_id_dir = raw_dir / args.raw_by_id_dir_name
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    raw_by_id_dir.mkdir(parents=True, exist_ok=True)
    cleared_raw_by_id_files = clear_previous_per_id_jsonl(raw_by_id_dir)

    raw_jsonl_path = raw_dir / "insertion_electrodes_raw.jsonl"
    flat_parquet_path = processed_dir / "insertion_electrodes_flat.parquet"
    flat_csv_path = processed_dir / "insertion_electrodes_flat.csv"
    modeling_parquet_path = processed_dir / "insertion_electrodes_modeling_view.parquet"
    meta_path = meta_dir / "download_meta.json"

    started_at = datetime.now(timezone.utc).isoformat()
    meta: Dict[str, Any] = {
        "dataset": "materials.insertion_electrodes",
        "started_at_utc": started_at,
        "batch_size": args.batch_size,
        "sleep_seconds": args.sleep_seconds,
        "max_retries": args.max_retries,
        "raw_by_id_dir_name": args.raw_by_id_dir_name,
        "cleared_previous_raw_by_id_jsonl_files": cleared_raw_by_id_files,
        "requested_priority_fields": DEFAULT_PRIORITY_FIELDS,
    }

    flat_records: List[Dict[str, Any]] = []
    total_docs = 0
    per_id_file_count = 0
    per_id_paths: List[str] = []
    seen_record_ids: set[str] = set()
    per_id_key_usage: Dict[str, int] = {}

    with MPRester(api_key) as mpr:
        # 先记录上游数据库版本，保证后续每个输出产物都能追溯到
        # 一个明确的 Materials Project 数据快照。
        try:
            db_version = retry_call(mpr.get_database_version, args.max_retries, args.sleep_seconds)
        except Exception as exc:  # noqa: BLE001
            db_version = None
            meta["database_version_error"] = str(exc)
        meta["database_version"] = db_version

        # 主动查询当前 endpoint 的可用字段，降低字段名漂移导致的崩溃风险。
        try:
            available_fields_obj = mpr.materials.insertion_electrodes.available_fields
            available_fields = sorted(list(available_fields_obj)) if available_fields_obj else []
        except Exception as exc:  # noqa: BLE001
            available_fields = []
            meta["available_fields_error"] = str(exc)

        requested_fields, effective_fields, dropped_fields = resolve_search_fields(available_fields)
        meta["available_fields"] = available_fields
        meta["requested_fields"] = requested_fields
        meta["effective_fields"] = effective_fields
        meta["dropped_fields"] = dropped_fields

        endpoint = mpr.materials.insertion_electrodes
        docs_iter, search_kwargs_used, strategy_errors = fetch_all_docs(
            endpoint=endpoint,
            fields=effective_fields,
            batch_size=args.batch_size,
            max_retries=args.max_retries,
            sleep_seconds=args.sleep_seconds,
        )
        meta["search_kwargs_used"] = search_kwargs_used
        meta["search_strategy_errors"] = strategy_errors

        # 在流式读取 API 结果时，同时做三件事：
        # 1. 写入一份完整 raw 总文件
        # 2. 按解析出的唯一 ID 写入单独文件，方便本地按样本访问
        # 3. 在内存中累计扁平化结果，供最终表格输出使用
        #
        # 如果未来数据量再大很多，可以再改成分块写 dataframe；
        # 但对当前工作流来说，先保持逻辑简单且稳妥更重要。
        with raw_jsonl_path.open("w", encoding="utf-8") as raw_f:
            for doc in track(docs_iter, description="下载 insertion_electrodes"):
                row = doc_to_dict(doc)
                line = json.dumps(row, ensure_ascii=False) + "\n"
                raw_f.write(line)

                record_id_key, record_id = resolve_record_id(row)
                per_id_key_usage[record_id_key] = per_id_key_usage.get(record_id_key, 0) + 1
                per_id_path = per_id_raw_path(raw_by_id_dir, record_id)
                if record_id not in seen_record_ids:
                    seen_record_ids.add(record_id)
                    per_id_paths.append(str(per_id_path))
                    per_id_file_count += 1
                # 使用追加模式，避免多个文档落在同一个解析后 ID 时被覆盖。
                with per_id_path.open("a", encoding="utf-8") as per_id_f:
                    per_id_f.write(line)

                flat_records.append(flatten_record(row))
                total_docs += 1

    # 完成 raw 写入后，再统一构建适合分析的表格输出。
    # Parquet 是主格式，CSV 主要用于快速查看和兼容性兜底。
    df = pd.DataFrame(flat_records)
    df.to_parquet(flat_parquet_path, index=False)
    df.to_csv(flat_csv_path, index=False)

    # 额外输出一份更轻量的建模准备表，方便后续直接接训练脚本。
    modeling_df = build_modeling_view(df)
    modeling_df.to_parquet(modeling_parquet_path, index=False)

    finished_at = datetime.now(timezone.utc).isoformat()
    meta.update(
        {
            "finished_at_utc": finished_at,
            "total_documents": total_docs,
            "flat_table_rows": int(df.shape[0]),
            "flat_table_columns": int(df.shape[1]),
            "flat_columns": list(df.columns),
            "output_files": {
                "raw_jsonl": str(raw_jsonl_path),
                "raw_jsonl_by_id_dir": str(raw_by_id_dir),
                "flat_parquet": str(flat_parquet_path),
                "flat_csv": str(flat_csv_path),
                "modeling_parquet": str(modeling_parquet_path),
            },
            "raw_jsonl_by_id_files": per_id_paths,
            "raw_jsonl_by_id_file_count": per_id_file_count,
            "raw_jsonl_by_id_id_source_counts": per_id_key_usage,
            "modeling_view_columns": list(modeling_df.columns),
            "modeling_view_notes": {
                "sample_id_source": next((c for c in ["battery_id", "material_id", "id", "_id"] if c in df.columns), None),
                "group_key_rule": "Group key columns are direct string-casted copies when source columns exist.",
            },
        }
    )

    # 把本次运行中的可复现信息和兼容性信息都写入 meta，
    # 方便后续明确知道“请求了什么、实际返回了什么”。
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("下载完成。")
    print(f"文档总数: {total_docs}")
    print(f"实际请求字段数: {len(meta['effective_fields'])}")
    print(f"数据库版本: {meta.get('database_version')}")
    print(f"Raw JSONL: {raw_jsonl_path}")
    print(f"按 ID 拆分的 Raw 目录: {raw_by_id_dir}")
    print(f"按 ID 拆分的文件数: {per_id_file_count}")
    print(f"扁平 Parquet: {flat_parquet_path}")
    print(f"扁平 CSV: {flat_csv_path}")
    print(f"建模 Parquet: {modeling_parquet_path}")
    print(f"Meta JSON: {meta_path}")


if __name__ == "__main__":
    main()
