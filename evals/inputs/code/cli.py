import argparse

from reports import low_stock, stock_table
from store import Store


def build_parser():
    parser = argparse.ArgumentParser(prog="stock")
    parser.add_argument("--file", default="stock.json")
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add")
    add.add_argument("sku")
    add.add_argument("name")
    add.add_argument("quantity", type=int)
    move = commands.add_parser("move")
    move.add_argument("sku")
    move.add_argument("change", type=int)
    commands.add_parser("list")
    commands.add_parser("low")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    store = Store(args.file)
    if args.command == "add":
        store.add(args.sku, args.name, args.quantity)
        store.save()
    elif args.command == "move":
        print(store.adjust(args.sku, args.change))
        store.save()
    elif args.command == "list":
        print(stock_table(store.items))
    else:
        print(stock_table(low_stock(store.items)))


if __name__ == "__main__":
    main()
