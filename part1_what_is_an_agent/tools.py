"""Toy tools for the laptop-research example (Part 1 uses fake data on purpose)."""

LAPTOPS = [
    {"name": "ThinkBook Dev 14", "price_eur": 1299, "ram_gb": 32},
    {"name": "AeroBook Pro 16", "price_eur": 1899, "ram_gb": 32},
    {"name": "Budget Slate 15", "price_eur": 799, "ram_gb": 8},
    {"name": "CodeStation 15", "price_eur": 1449, "ram_gb": 32},
]


def search_laptops(max_price_eur: int, min_ram_gb: int = 16) -> list[dict]:
    return [
        l for l in LAPTOPS
        if l["price_eur"] <= max_price_eur and l["ram_gb"] >= min_ram_gb
    ]


TOOLS = {"search_laptops": search_laptops}
TOOLS_DESCRIPTION = (
    "search_laptops(max_price_eur: int, min_ram_gb: int = 16) -> list of laptops"
)
