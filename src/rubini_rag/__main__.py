"""Linha de comando: python -m rubini_rag {index | search | ask}."""

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rubini_rag", description="Perguntas sobre o Rubini Training.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="calcula os embeddings e grava o índice")
    commands.add_parser("search", help="mostra os trechos achados, sem chamar o modelo").add_argument("question")
    ask = commands.add_parser("ask", help="responde uma pergunta")
    ask.add_argument("question")
    ask.add_argument("--show-context", action="store_true", help="mostra os trechos usados")
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")  # acentos no terminal do Windows

    # Importados depois de ler os argumentos, para o --help responder na hora.
    from rubini_rag.chain import build_chain
    from rubini_rag.llm import MissingKeyError, make_llm
    from rubini_rag.pipeline import build_retriever

    retriever = build_retriever()
    if args.command == "index":
        print(f"Índice pronto: {len(retriever.bm25.documents)} chunks.")
    elif args.command == "search":
        for position, document in enumerate(retriever.invoke(args.question), start=1):
            print(f"{position}. [{document.metadata['faq_id']}] {document.metadata['question']}")
    else:
        try:
            llm = make_llm()
        except MissingKeyError as error:
            print(error, file=sys.stderr)
            return 2
        result = build_chain(retriever, llm).invoke(args.question)
        print(result["answer"])
        if args.show_context:
            print("\nTrechos usados:", ", ".join(d.metadata["faq_id"] for d in result["documents"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
