"""Level 1: a workflow. Steps are fixed by the developer, not decided by the model."""
from .tools import search_laptops


def laptop_workflow(max_price_eur: int) -> str:
    results = search_laptops(max_price_eur)  # step 1, always
    if not results:  # step 2, always
        return "No laptop matches."
    best = min(results, key=lambda l: l["price_eur"])  # step 3, always
    return f"Best pick: {best['name']} at EUR {best['price_eur']}"
