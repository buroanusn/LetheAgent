"""LetheAgent CLI - Rich interactive REPL with ASCII art banner."""
from __future__ import annotations

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt
from rich.columns import Columns
from rich.text import Text

from lethe_agent.core.facade import LetheAgent
from lethe_agent.llm.adapter import LLMAdapter
from lethe_agent.models import LetheConfig


MODEL_CACHE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models_cache", "BAAI", "bge-small-zh-v1___5",
)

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


def get_memory_stats(sqlite_path: str) -> dict:
    """Get quick memory stats."""
    try:
        import sqlite3
        conn = sqlite3.connect(sqlite_path)
        conn.row_factory = sqlite3.Row
        total = conn.execute("SELECT COUNT(*) as c FROM memories").fetchone()["c"]
        active = conn.execute("SELECT COUNT(*) as c FROM memories WHERE status='active'").fetchone()["c"]
        conn.close()
        return {"total": total, "active": active}
    except Exception:
        return {"total": 0, "active": 0}


def print_banner(console: Console, llm_model: str, embedder_name: str, stats: dict):
    """Print the startup banner."""
    # Left side: ASCII art
    ascii_text = Text(LETHE_ASCII, style="bold cyan")

    # Right side: info
    info_lines = []
    info_lines.append(Text("LetheAgent v0.1.0", style="bold white"))
    info_lines.append(Text("记忆不是存储一切，而是知道该忘记什么。", style="dim"))
    info_lines.append(Text(""))
    info_lines.append(Text("Commands", style="bold yellow"))
    info_lines.append(Text("  .memory <query>  检索记忆", style="white"))
    info_lines.append(Text("  .dream           梦境巩固", style="white"))
    info_lines.append(Text("  .forget <query>  慈悲遗忘", style="white"))
    info_lines.append(Text("  .stats           记忆统计", style="white"))
    info_lines.append(Text("  .quit            退出", style="white"))
    info_lines.append(Text(""))
    info_lines.append(Text("System", style="bold yellow"))
    info_lines.append(Text(f"  LLM: {llm_model}", style="white"))
    info_lines.append(Text(f"  Embedding: {embedder_name}", style="white"))
    info_lines.append(Text(f"  Memories: {stats['active']} active / {stats['total']} total", style="white"))

    # Build info panel
    info_panel = Panel(
        "\n".join(str(line) for line in info_lines),
        border_style="cyan",
        padding=(0, 1),
    )

    # Layout: ASCII on left, info on right
    console.print()
    console.print(Panel.fit(
        ascii_text,
        border_style="cyan",
        title="[bold cyan]🌊 LetheAgent[/bold cyan]",
        subtitle="[dim]The Old Man on the River of Forgetting[/dim]",
    ))
    console.print(info_panel)
    console.print()


def run_cli():
    console = Console()

    config = LetheConfig()
    llm = LLMAdapter.from_env()

    has_local_model = os.path.exists(MODEL_CACHE)
    if has_local_model:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_CACHE)
        class _Emb:
            def embed(self, t): return _model.encode(t).tolist()
        embedder = _Emb()
        embedder_name = "BGE-small-zh (本地)"
    else:
        embedder = None
        embedder_name = "hash fallback"

    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lethe_data")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(os.path.join(data_dir, "chroma"), exist_ok=True)
    sqlite_path = os.path.join(data_dir, "memories.db")

    agent = LetheAgent(
        user_id="cli_user",
        config=config,
        llm=llm,
        embedder=embedder,
        sqlite_path=sqlite_path,
        chroma_dir=os.path.join(data_dir, "chroma"),
    )

    stats = get_memory_stats(sqlite_path)
    print_banner(console, llm.model, embedder_name, stats)

    while True:
        try:
            user_input = Prompt.ask("[bold green]✦[/bold green]")
        except (EOFError, KeyboardInterrupt):
            break

        cmd = user_input.strip()
        if not cmd:
            continue

        if cmd == ".quit":
            break

        elif cmd.startswith(".memory"):
            query = cmd[7:].strip()
            if not query:
                console.print("[dim]用法: .memory <查询内容>[/dim]")
                continue
            cards = asyncio.run(agent.recall(query))
            if cards:
                console.print(f"\n[bold cyan]找到 {len(cards)} 条记忆:[/bold cyan]")
                for c in cards:
                    console.print(Panel(
                        c.to_text(),
                        title=f"[cyan]{c.memory_id}[/cyan]",
                        subtitle=f"强度:{c.strength:.3f}",
                        border_style="dim",
                    ))
            else:
                console.print("[dim]未找到相关记忆[/dim]")

        elif cmd == ".dream":
            console.print("[dim]正在执行梦境巩固...[/dim]")
            agent.dream(force=True)
            console.print("[green]梦境巩固完成[/green]")

        elif cmd.startswith(".forget"):
            query = cmd[7:].strip()
            if not query:
                console.print("[dim]用法: .forget <要遗忘的内容>[/dim]")
                continue
            agent.forget(query)
            console.print(f"[dim]已归档与 '{query}' 相关的记忆[/dim]")

        elif cmd == ".stats":
            s = get_memory_stats(sqlite_path)
            console.print(Panel(
                f"[bold]活跃记忆:[/bold] {s['active']}\n"
                f"[bold]总记忆数:[/bold] {s['total']}\n"
                f"[bold]LLM:[/bold] {llm.model}\n"
                f"[bold]Embedding:[/bold] {embedder_name}",
                title="📊 统计",
                border_style="cyan",
            ))

        else:
            console.print(f"[dim]⟳ 检索记忆并生成回答...[/dim]")
            try:
                response = asyncio.run(agent.answer(cmd))
                console.print()
                console.print(Panel(
                    Markdown(response),
                    title="[bold cyan]LetheAgent[/bold cyan]",
                    border_style="cyan",
                ))
            except Exception as e:
                console.print(f"[red]错误: {e}[/red]")

    console.print("\n[dim]再见，愿你的记忆清澈如水。[/dim]\n")


if __name__ == "__main__":
    run_cli()
