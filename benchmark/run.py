"""LetheAgent Benchmark Runner - expanded with large-scale tests."""
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark.systems import ALL_SYSTEMS
from benchmark.metrics import recall_at_k, precision_at_k, mrr, map_score, drift_score
from benchmark.test_cases import (
    CONVERSATIONS, RETRIEVAL_TEST_CASES, DECAY_TEST_CASES,
    DRIFT_QUERIES, LARGE_MEMORY_CONVERSATIONS, LARGE_MEMORY_QUERIES,
)

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress


console = Console()


def bench_retrieval(system_cls, tmp_dir: str) -> dict:
    system = system_cls(tmp_dir)
    for conv in CONVERSATIONS:
        system.ingest(conv["text"])

    results = {"recall@5": [], "precision@5": [], "mrr": [], "map": []}
    for query, expected, category in RETRIEVAL_TEST_CASES:
        retrieved = system.recall(query, top_k=5)
        results["recall@5"].append(recall_at_k(retrieved, expected, k=5))
        results["precision@5"].append(precision_at_k(retrieved, expected, k=5))
        results["mrr"].append(mrr(retrieved, expected))
        results["map"].append(map_score(retrieved, expected))

    return {k: sum(v) / len(v) if v else 0 for k, v in results.items()}


def bench_retrieval_by_category(system_cls, tmp_dir: str) -> dict:
    system = system_cls(tmp_dir)
    for conv in CONVERSATIONS:
        system.ingest(conv["text"])

    by_cat = {}
    for query, expected, category in RETRIEVAL_TEST_CASES:
        if category not in by_cat:
            by_cat[category] = []
        retrieved = system.recall(query, top_k=5)
        by_cat[category].append(recall_at_k(retrieved, expected, k=5))

    return {cat: sum(v) / len(v) for cat, v in by_cat.items()}


def bench_decay(system_cls, tmp_dir: str) -> dict:
    system = system_cls(tmp_dir)
    for conv in CONVERSATIONS:
        system.ingest(conv["text"])

    if hasattr(system, "apply_decay"):
        system.apply_decay(30)

    if hasattr(system, "sqlite"):
        all_mems = system.sqlite.get_all_active("bench")
        avg_strength = sum(m.get("strength", 0) for m in all_mems) / max(len(all_mems), 1)
    else:
        avg_strength = 0

    return {"avg_strength_30d": round(avg_strength, 3)}


def bench_drift(system_cls, tmp_dir: str) -> dict:
    system = system_cls(tmp_dir)
    drift_conversations = [
        "客户王五的项目Alpha预算从10万加到了15万，下周一必须到账。",
        "王五说项目Alpha的风险评估报告已经完成了，没有重大问题。",
        "上周三的会议上，王五承诺在月底前支付尾款8万元。",
        "李四律师负责的项目Beta合同模板需要更新，因为最新的证券法规变了。",
        "项目Beta的预算只有5万，李四说经费紧张。",
        "李四提醒我项目Beta的尽职调查报告下周三截止。",
        "赵六的项目Gamma是个跨境并购案，标的公司估值2000万美元。",
        "赵六要求我们在两周内完成反垄断审查材料。",
        "项目Gamma的律师费是50万，分三期支付。",
        "孙七的公司准备在科创板IPO，预计明年上半年提交申请。",
        "孙七公司的估值是8亿人民币，A轮投资人持股15%。",
        "周八公司有个劳动纠纷，前员工索赔120万。",
        "周八说这个案子胜算不大，建议和解，预算20万以内。",
    ]
    for text in drift_conversations:
        system.ingest(text)

    scores = []
    for query, correct_client, correct_value in DRIFT_QUERIES:
        retrieved = system.recall(query, top_k=3)
        score = drift_score(retrieved, correct_client, correct_value)
        scores.append(score)

    return {
        "drift_accuracy": sum(scores) / len(scores) if scores else 0,
        "perfect": sum(1 for s in scores if s == 1.0),
        "partial": sum(1 for s in scores if s == 0.5),
        "miss": sum(1 for s in scores if s == 0.0),
    }


def bench_large_scale(system_cls, tmp_dir: str) -> dict:
    system = system_cls(tmp_dir)
    start = time.time()
    for conv in LARGE_MEMORY_CONVERSATIONS:
        system.ingest(conv)
    ingest_time = time.time() - start

    start = time.time()
    correct = 0
    for query, expected, _ in LARGE_MEMORY_QUERIES:
        retrieved = system.recall(query, top_k=3)
        r = recall_at_k(retrieved, expected, k=3)
        if r > 0.5:
            correct += 1
    query_time = time.time() - start

    return {
        "ingest_time": round(ingest_time, 2),
        "query_time": round(query_time, 2),
        "accuracy": round(correct / len(LARGE_MEMORY_QUERIES), 3),
        "mem_count": len(LARGE_MEMORY_CONVERSATIONS),
        "queries_count": len(LARGE_MEMORY_QUERIES),
    }


def run_full_benchmark():
    console.print(Panel.fit(
        "[bold cyan]LetheAgent Memory Benchmark[/bold cyan]\n"
        "[dim]5种系统 × 5个维度 × 100+查询[/dim]",
        title="📊 Benchmark v2",
    ))

    all_results = {}

    with Progress() as progress:
        total = len(ALL_SYSTEMS) * 5
        task = progress.add_task("[green]Running...", total=total)

        for system_cls in ALL_SYSTEMS:
            name = system_cls.name
            all_results[name] = {}

            with tempfile.TemporaryDirectory() as d:
                all_results[name]["retrieval"] = bench_retrieval(system_cls, d)
                progress.advance(task)

            with tempfile.TemporaryDirectory() as d:
                all_results[name]["by_category"] = bench_retrieval_by_category(system_cls, d)
                progress.advance(task)

            with tempfile.TemporaryDirectory() as d:
                all_results[name]["decay"] = bench_decay(system_cls, d)
                progress.advance(task)

            with tempfile.TemporaryDirectory() as d:
                all_results[name]["drift"] = bench_drift(system_cls, d)
                progress.advance(task)

            with tempfile.TemporaryDirectory() as d:
                all_results[name]["large_scale"] = bench_large_scale(system_cls, d)
                progress.advance(task)

    display_results(all_results)


def display_results(results: dict):

    # ── 表1: 检索准确率 ──
    t1 = Table(title="检索准确率对比（40个测试查询）", show_header=True, header_style="bold magenta")
    t1.add_column("系统", style="cyan", width=16)
    t1.add_column("Recall@5", justify="center")
    t1.add_column("Precision@5", justify="center")
    t1.add_column("MRR", justify="center")
    t1.add_column("MAP", justify="center")
    for name, data in results.items():
        r = data["retrieval"]
        t1.add_row(name, f"{r['recall@5']:.3f}", f"{r['precision@5']:.3f}", f"{r['mrr']:.3f}", f"{r['map']:.3f}")
    console.print()
    console.print(t1)

    # ── 表2: 分类检索 ──
    all_cats = set()
    for data in results.values():
        all_cats.update(data["by_category"].keys())
    sorted_cats = sorted(all_cats)

    t2 = Table(title="分类检索 Recall@5", show_header=True, header_style="bold magenta")
    t2.add_column("系统", style="cyan", width=16)
    for cat in sorted_cats:
        t2.add_column(cat, justify="center", width=10)
    for name, data in results.items():
        row = [name]
        for cat in sorted_cats:
            v = data["by_category"].get(cat, 0)
            row.append(f"{v:.2f}")
        t2.add_row(*row)
    console.print()
    console.print(t2)

    # ── 表3: 遗忘曲线 ──
    t3 = Table(title="遗忘曲线对比（30天后平均强度）", show_header=True, header_style="bold magenta")
    t3.add_column("系统", style="cyan", width=16)
    t3.add_column("平均强度", justify="center")
    for name, data in results.items():
        d = data["decay"]
        t3.add_row(name, f"{d['avg_strength_30d']:.3f}")
    console.print()
    console.print(t3)

    # ── 表4: 漂移 ──
    t4 = Table(title="记忆漂移对比（10个客户区分查询）", show_header=True, header_style="bold magenta")
    t4.add_column("系统", style="cyan", width=16)
    t4.add_column("准确率", justify="center")
    t4.add_column("完全匹配", justify="center")
    t4.add_column("部分匹配", justify="center")
    t4.add_column("错误", justify="center")
    for name, data in results.items():
        d = data["drift"]
        t4.add_row(name, f"{d['drift_accuracy']:.3f}", str(d["perfect"]), str(d["partial"]), str(d["miss"]))
    console.print()
    console.print(t4)

    # ── 表5: 大规模压力测试 ──
    t5 = Table(title="大规模压力测试（150条记忆，40个查询）", show_header=True, header_style="bold magenta")
    t5.add_column("系统", style="cyan", width=16)
    t5.add_column("写入耗时", justify="center")
    t5.add_column("查询耗时", justify="center")
    t5.add_column("准确率", justify="center")
    t5.add_column("记忆数", justify="center")
    for name, data in results.items():
        d = data["large_scale"]
        t5.add_row(name, f"{d['ingest_time']}s", f"{d['query_time']}s", f"{d['accuracy']:.3f}", str(d["mem_count"]))
    console.print()
    console.print(t5)

    # ── 总结 ──
    lethe = results.get("LetheAgent", {})
    vector = results.get("VectorOnly", {})
    fts = results.get("FTS5Only", {})
    decay = results.get("VectorDecay", {})

    console.print()
    console.print(Panel(
        f"[bold]检索能力[/bold]\n"
        f"  VectorOnly:  Recall={vector['retrieval']['recall@5']:.3f}  MRR={vector['retrieval']['mrr']:.3f}\n"
        f"  FTS5Only:    Recall={fts['retrieval']['recall@5']:.3f}  MRR={fts['retrieval']['mrr']:.3f}\n"
        f"  LetheAgent:  Recall={lethe['retrieval']['recall@5']:.3f}  MRR={lethe['retrieval']['mrr']:.3f}\n\n"
        f"[bold]遗忘管理[/bold]\n"
        f"  VectorDecay (指数): 30天后强度={decay['decay']['avg_strength_30d']:.3f}\n"
        f"  LetheAgent (幂律):   30天后强度={lethe['decay']['avg_strength_30d']:.3f}\n\n"
        f"[bold]抗漂移[/bold]\n"
        f"  VectorOnly: {vector['drift']['drift_accuracy']:.3f}\n"
        f"  FTS5Only:   {fts['drift']['drift_accuracy']:.3f}\n"
        f"  LetheAgent: {lethe['drift']['drift_accuracy']:.3f}\n\n"
        f"[bold]大规模性能[/bold]\n"
        f"  LetheAgent: 写入{lethe['large_scale']['ingest_time']}s  查询{lethe['large_scale']['query_time']}s  准确率{lethe['large_scale']['accuracy']:.3f}",
        title="📈 综合结论",
    ))


if __name__ == "__main__":
    run_full_benchmark()
