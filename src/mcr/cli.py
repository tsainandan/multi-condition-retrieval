"""The search tool on the command line (PLAN-7.md). Run it with "uv run mcr"."""

import argparse
import sys
import textwrap
import time

from mcr.config import load_config
from mcr.library import DATASETS, Library


def main(arguments=None):
    parser = argparse.ArgumentParser(
        prog="mcr", description="Search with several conditions, on this computer only."
    )
    parser.add_argument("--config", default="configs/tool.yaml", help="settings (default: %(default)s)")
    commands = parser.add_subparsers(dest="command", required=True)
    search = commands.add_parser("search", help="search a collection; without words, it asks for them")
    search.add_argument("words", nargs="?")
    search.add_argument("--in", dest="name", required=True, help="name of the collection")
    search.add_argument("--show", type=int, help="results to show (default: 10, and 100 with --deep)")
    depth = search.add_mutually_exclusive_group()
    depth.add_argument("--quick", action="store_true", help="stop after the reranker's first documents")
    depth.add_argument("--deep", action="store_true", help="read more documents, which takes longer")
    commands.add_parser("list", help="show the collections")
    add = commands.add_parser(
        "add", help="search a folder of text, Markdown and PDF files; run it again to update"
    )
    add.add_argument("folder")
    add.add_argument("--name", required=True, help="name of the collection")
    stored = commands.add_parser("import", help="make a collection of a dataset the experiments have stored")
    stored.add_argument("name", choices=sorted(DATASETS))
    serve = commands.add_parser("serve", help="open the search page on this computer")
    serve.add_argument("--port", type=int, default=8765, help="(default: %(default)s)")
    args = parser.parse_args(arguments)
    library = Library(load_config(args.config))
    if library.published and args.command in ("search", "add", "serve"):
        print(PUBLISHED, file=sys.stderr, flush=True)
    try:
        COMMANDS[args.command](library, args)
    except (ValueError, OSError) as problem:
        sys.exit(f"mcr: {problem}")
    except KeyboardInterrupt:
        sys.exit("\nstopped")


def run_list(library, args):
    for name in library.names():
        print(f"{name}: {library.size(name):,} passages")
    if not library.names():
        print('no collections yet; "mcr add FOLDER --name NAME" makes one')


def run_import(library, args):
    start = time.time()
    library.import_stored(args.name)
    print(f"{args.name}: {library.size(args.name):,} passages, ready after {time.time() - start:.0f} seconds")


def run_add(library, args):
    start = time.time()
    report = library.add(args.folder, args.name)
    print(
        f"{args.name}: {report['new']:,} new files, {report['changed']:,} changed, {report['removed']:,} removed. "
        f"{library.size(args.name):,} passages, ready after {time.time() - start:.0f} seconds"
    )
    if report["skipped"]:
        print(f"{len(report['skipped']):,} files can't be searched:")
        for path, reason in sorted(report["skipped"].items())[:SKIPPED_SHOWN]:
            print(f"  {path}: {reason}")
        if len(report["skipped"]) > SKIPPED_SHOWN:
            print(f"  ... and {len(report['skipped']) - SKIPPED_SHOWN:,} more")


def run_serve(library, args):
    from mcr.page import make_server

    server = make_server(library, args.port)
    print("loading the models ...", flush=True)
    library.load()
    library.warm_up()
    print(f"open http://127.0.0.1:{args.port} in your browser. Ctrl+C stops the tool.", flush=True)
    server.serve_forever()


def run_search(library, args):
    library.open(args.name)
    print("loading the models ...", file=sys.stderr, flush=True)
    library.load()
    if args.words is not None:
        show_search(library, args.words, args)
        return
    while True:
        try:
            words = input("\nsearch (empty to stop): ")
        except EOFError:
            return
        if not words.strip():
            return
        show_search(library, words, args)


def show_search(library, words, args):
    """Report every step on the way, then show the last list."""
    show = (100 if args.deep else 10) if args.show is None else args.show
    for step in library.search(args.name, words, show, args.deep):
        what = "first list" if step["name"] == "first" else f"{step['name']} passages"
        print(f"  {what} after {step['seconds']:.1f} s", file=sys.stderr, flush=True)
        if args.quick and step["name"] != "first":
            break
    if not step["results"]:
        print("nothing found")
    bold = ("\033[1m", "\033[0m") if sys.stdout.isatty() else ("", "")
    for number, result in enumerate(step["results"], 1):
        where = [result[key] for key in ("title", "file", "place") if result[key]]
        print(f"\n{number:3}. {' - '.join(where) or 'untitled'}")
        text = "".join(f"{bold[0]}{piece}{bold[1]}" if word else piece for piece, word in result["pieces"])
        print(textwrap.indent(textwrap.fill(" ".join(text.split()), 96), "     "))


COMMANDS = {"search": run_search, "list": run_list, "add": run_add, "import": run_import, "serve": run_serve}
SKIPPED_SHOWN = 10
PUBLISHED = "using the published models (about 2.1 GB, downloaded from huggingface.co the first time)"


if __name__ == "__main__":
    main()
