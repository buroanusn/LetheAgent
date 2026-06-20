"""LetheAgent End-to-End Demo - 律师工作场景完整演示"""
import asyncio
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown
from rich.prompt import Prompt
from rich.columns import Columns
from rich.text import Text

from lethe_agent.core.facade import LetheAgent
from lethe_agent.llm.adapter import LLMAdapter
from lethe_agent.models import LetheConfig


MODEL_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models_cache", "BAAI", "bge-small-zh-v1___5")

LETHE_ASCII = r"""
              ⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣀⣤⣶⣿⣿⣷⣄⠀⠀⠀⠀⠀⠀⠀⠀⠀
              ⠀⠀⠀⠀⠀⠀⠀⣠⣴⣿⣿⣿⣿⣿⣿⣿⣿⣷⡀⠀⠀⠀⠀⠀⠀⠀
              ⠀⠀⠀⠀⠀⣠⣾⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣷⡀⠀⠀⠀⠀⠀
              ⠀⠀⠀⠀⣴⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣷⠀⠀⠀⠀⠀
              ⠀⠀⢀⣾⣿⣿⡿⠋⠀⠀⠀⠀⠀⠀⠀⠀⠙⢿⣿⣿⣿⣆⠀⠀⠀
              ⠀⠀⣼⣿⣿⡟⠀⠀⠀⢀⣀⣀⠀⠀⠀⠀⠀⠀⢻⣿⣿⣿⣇⠀⠀
              ⠀⢸⣿⣿⡿⠀⠀⠀⣴⣿⣿⣿⣿⣷⡀⠀⠀⠀⢸⣿⣿⣿⡇⠀⠀
              ⠀⣾⣿⣿⠀⠀⠀⠀⠘⢿⣿⣿⡿⠋⠀⠀⠀⠀⣸⣿⣿⣿⠀⠀⠀
              ⢠⣿⣿⡇⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢀⣿⣿⣿⡇⠀⠀⠀
              ⣼⣿⣿⡇⠀⠀⠀⠀⠀⠀⠈⠀⠀⠀⠀⠀⠀⢸⣿⣿⣿⠀⠀⠀⠀
              ⣿⣿⣿⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢸⣿⣿⣿⠀⠀⠀⠀
              ⠹⣿⣿⡀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢀⣾⣿⣿⠃⠀⠀⠀⠀
              ⠀⠈⠻⣷⡀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣠⣾⡿⠋⠀⠀⠀⠀⠀⠀
              ⠀⠀⠀⠈⠛⢶⣄⡀⠀⠀⠀⠀⣀⣴⠾⠛⠁⠀⠀⠀⠀⠀⠀⠀⠀
              ⠀⠀⠀⠀⠀⠀⠉⠛⠿⠿⠿⠛⠉⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
              ⡿⠋⠉⡉⠉⠉⠀⠀⠀⠀⠀⠀⠀⠉⠉⠉⢹⡏⠉⠉⠉⠉⣷⡀
              ⣇⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢸⡇
              ⠻⡄⠀⠀⠀⠀⠀⣀⣀⣀⡀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣿⠃
              ⠀⠙⠶⣤⣤⣶⠿⠛⠉⠁⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢀⣤⠾⠃
              ⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
"""


class LocalEmbedder:
    def __init__(self, model_path: str):
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(model_path)

    def embed(self, text: str) -> list[float]:
        return self._model.encode(text).tolist()


def show_strength_table(console: Console, label: str, cards: list):
    """Show a table of memory cards with strength."""
    table = Table(show_header=True, header_style="bold", box=None, padding=(0, 1))
    table.add_column("ID", style="dim", width=16)
    table.add_column("内容", width=40)
    table.add_column("强度", justify="right", width=8)
    for c in cards:
        style = "bold green" if c.strength > 0.7 else "yellow" if c.strength > 0.4 else "red"
        table.add_row(c.memory_id[:12], c.text[:40], f"[{style}]{c.strength:.3f}[/{style}]")
    console.print(Panel(table, title=f"[bold]{label}[/bold]", border_style="cyan"))


def show_decay_report(console: Console, before: list, after: list):
    """Show dream consolidation report."""
    table = Table(show_header=True, header_style="bold", box=None, padding=(0, 1))
    table.add_column("记忆", width=35)
    table.add_column("衰减前", justify="right", width=8)
    table.add_column("衰减后", justify="right", width=8)
    table.add_column("变化", justify="right", width=8)

    before_map = {c.memory_id: c.strength for c in before}
    for c in after:
        b = before_map.get(c.memory_id, 0)
        diff = c.strength - b
        style = "green" if diff >= 0 else "red"
        arrow = "↑" if diff > 0 else "↓" if diff < 0 else "="
        table.add_row(
            c.text[:35],
            f"{b:.3f}",
            f"[{style}]{c.strength:.3f}[/{style}]",
            f"[{style}]{arrow}{abs(diff):.3f}[/{style}]",
        )
    console.print(Panel(table, title="[bold]🌙 梦境巩固报告[/bold]", border_style="magenta"))


def run_demo():
    console = Console()
    console.clear()

    # Banner
    ascii_text = Text(LETHE_ASCII, style="bold cyan")
    console.print(Panel.fit(ascii_text, border_style="cyan", title="[bold cyan]🌊 LetheAgent[/bold cyan]", subtitle="[dim]End-to-End Demo[/dim]"))

    config = LetheConfig()
    llm = LLMAdapter.from_env()
    embedder = LocalEmbedder(MODEL_CACHE)

    agent = LetheAgent(
        user_id="demo_user",
        config=config,
        llm=llm,
        embedder=embedder,
        sqlite_path="./demo_data/memories.db",
        chroma_dir="./demo_data/chroma",
    )

    console.print(f"[dim]LLM: {llm.model} | Embedding: BGE-small-zh (本地)[/dim]\n")

    # ═══════════════════════════════════════════════
    # Phase 1: 初始记忆注入
    # ═══════════════════════════════════════════════
    console.print(Panel("[bold]Phase 1: 初始记忆注入[/bold]\n模拟律师张三的一周工作记录", border_style="yellow"))

    stories = [
        ("📌 身份", "我是律师张三，专业领域是跨境并购和IPO，从业10年。"),
        ("📌 项目Alpha", "客户王五的项目Alpha预算从10万加到了15万，下周一必须到账。"),
        ("📌 风险评估", "李四律师说项目Alpha的风险评估报告已经完成了，没有重大问题。"),
        ("📌 付款承诺", "上周三的会议上，王五承诺在月底前支付尾款8万元。"),
        ("📌 项目Beta", "项目Beta的合同模板需要更新，因为最新的证券法规变了。"),
        ("📌 预算确认", "项目Beta的预算只有5万，李四说经费紧张。"),
    ]

    for label, text in stories:
        ids = asyncio.run(agent.ingest(text))
        console.print(f"  [green]✓[/green] {label}: {text[:45]}...")

    console.print()

    # 初始状态
    cards = asyncio.run(agent.recall("所有项目", top_k=10))
    show_strength_table(console, "📊 初始记忆状态", cards)

    # ═══════════════════════════════════════════════
    # Phase 2: 测试效应 - 检索即强化
    # ═══════════════════════════════════════════════
    console.print(Panel("[bold]Phase 2: 测试效应 — 检索即强化[/bold]\n每次检索都会增强记忆强度", border_style="yellow"))

    console.print("  [dim]第一次检索「王五」...[/dim]")
    cards1 = asyncio.run(agent.recall("王五", top_k=3))
    show_strength_table(console, "检索后状态", cards1)

    console.print("  [dim]第二次检索「王五」...[/dim]")
    cards2 = asyncio.run(agent.recall("王五", top_k=3))
    show_strength_table(console, "再次检索后", cards2)

    # ═══════════════════════════════════════════════
    # Phase 3: 冲突场景
    # ═══════════════════════════════════════════════
    console.print(Panel("[bold]Phase 3: 冲突场景 — 信息更新[/bold]\n王五的预算又变了！", border_style="yellow"))

    console.print("  [dim]王五打来电话：预算从15万加到20万...[/dim]")
    asyncio.run(agent.ingest("王五刚打电话说项目Alpha预算再次增加，从15万加到了20万，下周一必须全部到账。"))

    console.print("\n  [bold]检索「预算」查看冲突：[/bold]")
    cards_conflict = asyncio.run(agent.recall("预算", top_k=5))
    show_strength_table(console, "💰 预算相关记忆（新旧并存）", cards_conflict)

    console.print("  [yellow]⚠ 系统检测到两条矛盾的预算信息：15万 vs 20万[/yellow]")
    console.print("  [dim]（实际生产中会触发半自动冲突标记，等待用户裁决）[/dim]\n")

    # ═══════════════════════════════════════════════
    # Phase 4: 梦境巩固
    # ═══════════════════════════════════════════════
    console.print(Panel("[bold]Phase 4: 梦境巩固 — 幂律衰减[/bold]\n模拟深夜记忆整理", border_style="yellow"))

    before_cards = asyncio.run(agent.recall("所有项目", top_k=10))

    console.print("  [dim]执行 .dream（幂律衰减周期）...[/dim]")
    agent.dream(force=True)

    after_cards = asyncio.run(agent.recall("所有项目", top_k=10))
    show_decay_report(console, before_cards, after_cards)

    # ═══════════════════════════════════════════════
    # Phase 5: 自由对话
    # ═══════════════════════════════════════════════
    console.print(Panel("[bold]Phase 5: 自由对话[/bold]\n现在可以自由提问，系统会检索记忆并生成回答", border_style="yellow"))
    console.print("[dim]输入 .quit 退出演示[/dim]\n")

    while True:
        try:
            user_input = Prompt.ask("[bold green]You[/bold green]")
        except (EOFError, KeyboardInterrupt):
            break

        cmd = user_input.strip()
        if cmd == ".quit":
            break
        elif cmd.startswith(".memory"):
            query = cmd[7:].strip()
            if query:
                cards = asyncio.run(agent.recall(query))
                if cards:
                    show_strength_table(console, f"🔍 检索: {query}", cards)
                else:
                    console.print("[dim]未找到相关记忆[/dim]")
        elif cmd == ".dream":
            before = asyncio.run(agent.recall("all", top_k=10))
            agent.dream(force=True)
            after = asyncio.run(agent.recall("all", top_k=10))
            show_decay_report(console, before, after)
        elif cmd == ".stats":
            from lethe_agent.store.sqlite_store import SQLiteStore
            s = SQLiteStore(db_path="./demo_data/memories.db")
            all_mems = s.get_all_active("demo_user")
            console.print(Panel(f"活跃记忆: {len(all_mems)}", title="📊 统计", border_style="cyan"))
        elif cmd:
            console.print("[dim]⟳ 检索记忆并生成回答...[/dim]")
            try:
                response = asyncio.run(agent.answer(cmd))
                console.print(Panel(Markdown(response), title="[bold cyan]LetheAgent[/bold cyan]", border_style="cyan"))
            except Exception as e:
                console.print(f"[red]错误: {e}[/red]")

    console.print("\n[dim]再见，愿你的记忆清澈如水。[/dim]\n")


if __name__ == "__main__":
    run_demo()
