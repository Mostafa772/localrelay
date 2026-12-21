"""Order pricing rules for a small shop. All money is in cents."""


def bulk_discount(quantity):
    """Discount rate for a quantity: 10+ items get 5%, 50+ items get 12%."""
    if quantity < 0:
        raise ValueError("quantity cannot be negative")
    if quantity >= 50:
        return 0.12
    if quantity >= 10:
        return 0.05
    return 0.0


def line_total(unit_price, quantity):
    """Price of one order line after the bulk discount, rounded to whole cents."""
    gross = unit_price * quantity
    return round(gross * (1 - bulk_discount(quantity)))


def shipping(subtotal, express=False):
    """Free standard shipping from 5000 cents. Express always adds 900 cents."""
    cost = 0 if subtotal >= 5000 else 450
    if express:
        cost += 900
    return cost


def order_total(lines, express=False):
    """Total for a list of (unit_price, quantity) lines, including shipping. An empty order costs 0."""
    if not lines:
        return 0
    subtotal = sum(line_total(price, quantity) for price, quantity in lines)
    return subtotal + shipping(subtotal, express)
