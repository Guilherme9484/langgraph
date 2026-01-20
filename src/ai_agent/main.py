from .graph import build_graph


def run_cli() -> None:
    from .config import load_settings

    load_settings()
    app = build_graph()

    try:
        import os

        if os.getenv("EXPORT_GRAPH_MERMAID", "").strip().lower() in {"1", "true", "yes"}:
            graph = app.get_graph()
            mermaid = graph.draw_mermaid()
            with open("graph.mmd", "w", encoding="utf-8") as f:
                f.write(mermaid)
            print("Grafo exportado para graph.mmd")
    except Exception:
        pass

    state = {
        "user_input": "",
        "user_name": "",
        "stage": "",
        "retrieved_summary": "",
        "assistant_output": "",
    }

    while True:
        user_input = input("Voce: ").strip()
        if user_input.lower() in {"sair", "exit", "quit"}:
            break
        if not user_input:
            continue

        state["user_input"] = user_input
        state["assistant_output"] = ""
        result = app.invoke(state)
        state.update(result)
        print(f"IA: {state['assistant_output']}")


if __name__ == "__main__":
    run_cli()
