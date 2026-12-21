"""Reports about the current stock. Nothing in this file changes the stock."""

import csv
import io
from datetime import date, timedelta

COLUMNS = ("sku", "name", "quantity", "reorder_at")


def low_stock(items):
    """Items whose quantity is at or below their reorder level."""
    return {sku: item for sku, item in items.items() if item["quantity"] <= item["reorder_at"]}


def stock_table(items):
    """Plain text table with aligned columns, sorted by SKU."""
    if not items:
        return "No items."
    rows = [(sku, item["name"], str(item["quantity"]), str(item["reorder_at"])) for sku, item in sorted(items.items())]
    widths = [max(len(row[i]) for row in [COLUMNS, *rows]) for i in range(len(COLUMNS))]
    lines = ["  ".join(cell.ljust(width) for cell, width in zip(COLUMNS, widths)).rstrip()]
    lines.append("  ".join("-" * width for width in widths))
    for row in rows:
        lines.append("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())
    return "\n".join(lines)


def to_csv(items):
    """The same data as stock_table, as CSV text for spreadsheets."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(COLUMNS)
    for sku, item in sorted(items.items()):
        writer.writerow([sku, item["name"], item["quantity"], item["reorder_at"]])
    return buffer.getvalue()


def daily_usage(moves, today, days=30):
    """Average units used per day for each SKU.

    moves is a list of (day, sku, change) tuples. Only negative changes count
    as usage, because positive changes are deliveries. Moves older than the
    window are ignored, and so are moves dated after today.
    """
    start = today - timedelta(days=days - 1)
    used = {}
    for day, sku, change in moves:
        if change >= 0:
            continue
        if day < start or day > today:
            continue
        used[sku] = used.get(sku, 0) - change
    return {sku: total / days for sku, total in used.items()}


def days_left(items, usage):
    """Whole days until each item runs out. Items without any usage map to None."""
    result = {}
    for sku, item in items.items():
        rate = usage.get(sku, 0)
        if rate <= 0:
            result[sku] = None
        else:
            result[sku] = int(item["quantity"] / rate)
    return result


def reorder_date(days_until_empty, today, lead_time=7):
    """Last safe day to order so that new stock arrives before the old stock runs out.

    Returns None when the item is not being used, and today when it is
    already too late for the delivery to arrive in time.
    """
    if days_until_empty is None:
        return None
    if days_until_empty <= lead_time:
        return today
    return today + timedelta(days=days_until_empty - lead_time)


def order_quantity(item, rate, cover_days=45, pack_size=1):
    """Units to order so that stock covers cover_days, rounded up to full packs.

    The reorder level is kept as a safety margin on top of the expected usage.
    Never returns a negative number.
    """
    if pack_size < 1:
        raise ValueError("pack_size must be at least 1")
    needed = rate * cover_days + item["reorder_at"] - item["quantity"]
    if needed <= 0:
        return 0
    packs = int(needed // pack_size)
    if packs * pack_size < needed:
        packs += 1
    return packs * pack_size


def purchase_plan(items, moves, today=None, lead_time=7, cover_days=45, pack_sizes=None):
    """Combine the functions above into one list of purchase suggestions.

    Each suggestion is a dictionary with sku, name, order_by and quantity.
    Items that need nothing are left out. The most urgent item comes first,
    and items with the same date are sorted by SKU.
    """
    today = today or date.today()
    pack_sizes = pack_sizes or {}
    usage = daily_usage(moves, today)
    remaining = days_left(items, usage)
    plan = []
    for sku, item in items.items():
        order_by = reorder_date(remaining[sku], today, lead_time)
        if order_by is None:
            continue
        quantity = order_quantity(item, usage[sku], cover_days, pack_sizes.get(sku, 1))
        if quantity == 0:
            continue
        plan.append({"sku": sku, "name": item["name"], "order_by": order_by, "quantity": quantity})
    return sorted(plan, key=lambda entry: (entry["order_by"], entry["sku"]))


def plan_as_markdown(plan):
    """Markdown table of a purchase plan, or a short sentence when it is empty."""
    if not plan:
        return "Nothing to order."
    lines = ["| Order by | SKU | Name | Quantity |", "| --- | --- | --- | ---: |"]
    for entry in plan:
        lines.append(f"| {entry['order_by'].isoformat()} | {entry['sku']} | {entry['name']} | {entry['quantity']} |")
    return "\n".join(lines)


def dead_stock(items, moves, today, days=90):
    """SKUs that still have stock but had no usage in the last 90 days.

    The result is sorted by quantity, largest first, so that the items that
    take up the most space are at the top.
    """
    usage = daily_usage(moves, today, days)
    idle = [sku for sku, item in items.items() if item["quantity"] > 0 and sku not in usage]
    return sorted(idle, key=lambda sku: (-items[sku]["quantity"], sku))


def shrinkage(counted, items):
    """Compare a physical count with the recorded stock.

    counted maps SKU to the number of units found on the shelf. The result maps
    SKU to the difference: negative means that units are missing, positive
    means that more units were found than expected. SKUs that match exactly are
    left out. A SKU that was not counted is treated as unknown, not as zero, so
    it is left out as well.
    """
    result = {}
    for sku, found in counted.items():
        if sku not in items:
            raise KeyError(f"{sku} was counted but is not in the stock file")
        difference = found - items[sku]["quantity"]
        if difference != 0:
            result[sku] = difference
    return result


def shrinkage_summary(differences):
    """One sentence with the number of missing and surplus units."""
    missing = -sum(d for d in differences.values() if d < 0)
    surplus = sum(d for d in differences.values() if d > 0)
    if not missing and not surplus:
        return "The count matches the records."
    return f"{missing} units missing and {surplus} units more than recorded, across {len(differences)} SKUs."
