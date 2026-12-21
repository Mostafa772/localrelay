import json
import os


class Store:
    """Keeps items in memory and writes them to a JSON file."""

    def __init__(self, path):
        self.path = path
        self.items = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.items = json.load(f)

    def add(self, sku, name, quantity, reorder_at=5):
        if sku in self.items:
            raise KeyError(f"{sku} already exists")
        self.items[sku] = {"name": name, "quantity": quantity, "reorder_at": reorder_at}

    def adjust(self, sku, change):
        item = self.items[sku]
        if item["quantity"] + change < 0:
            raise ValueError("stock cannot go below zero")
        item["quantity"] += change
        return item["quantity"]

    def save(self):
        temp = self.path + ".tmp"
        with open(temp, "w", encoding="utf-8") as f:
            json.dump(self.items, f, indent=2)
        os.replace(temp, self.path)
