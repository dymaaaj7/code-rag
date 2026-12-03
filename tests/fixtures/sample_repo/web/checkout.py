import json
import urllib.request


def format_price(cents: int) -> str:
    """Format a price in cents as a currency string."""
    return f"{cents / 100:.2f} EUR"


def submit_order(order: dict) -> None:
    """Send the order to the payment provider."""
    request = urllib.request.Request(
        "https://example.com/orders", method="POST"
    )
    urllib.request.urlopen(request, data=json.dumps(order).encode())


class ShippingCalculator:
    def cost(self, grams: int) -> int:
        """Shipping cost for a parcel weight in grams."""
        return 990 if grams > 1000 else 490

    def is_free(self, total_cents: int) -> bool:
        return total_cents > 5000
