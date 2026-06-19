from __future__ import annotations

import asyncio

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt

from lethe_agent.core.facade import LetheAgent
from lethe_agent.models import LetheConfig


def run_cli():
    console = Console()
    console.print(Panel.fit(
        "[bold cyan]LetheAgent[/bold cyan] v0.1.0\n"
        "[dim]记忆不是存储一切，而是知道该忘记什么。[/dim]\n\n"
        "命令: .memory <query> | .dream | .quit",
        title="🌊 勒忒河",
    ))

    config = LetheConfig()
    agent = LetheAgent(user_id="cli_user", config=config)

    while True:
        try:
            user_input = Prompt.ask("\n[bold green]You[/bold green]")
        except (EOFError, KeyboardInterrupt):
            break

        if user_input.strip() == ".quit":
            break
        elif user_input.strip().startswith(".memory"):
            query = user_input.strip()[7:].strip()
            cards = asyncio.run(agent.recall(query))
            for card in cards:
                console.print(Panel(card.to_text(), title=f"记忆 {card.memory_id}"))
        elif user_input.strip() == ".dream":
            agent.dream(force=True)
            console.print("[dim]梦境巩固完成[/dim]")
        else:
            response = asyncio.run(agent.answer(user_input))
            console.print(Panel(Markdown(response), title="LetheAgent"))

    console.print("[dim]再见，愿你的记忆清澈如水。[/dim]")
