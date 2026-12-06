"""Map informal business words to the dataset's real column names (or meanings).

The mapping is injected into the code-generation prompt so a small model can resolve
phrasings such as "turnover by nation" to Revenue grouped by Country.
"""

from __future__ import annotations

# Profitability is a margin, computed per group from totals (not the mean of Profit_Margin_%).
PROFITABILITY = "Profit_Margin_% computed as total Profit / total Revenue * 100 per group"

SYNONYMS: dict[str, str] = {
    "sales": "Revenue",
    "turnover": "Revenue",
    "income": "Revenue",
    "takings": "Revenue",
    "earnings": "Profit",
    "gain": "Profit",
    "net income": "Profit",
    "margin": "Profit_Margin_%",
    "profitable": PROFITABILITY,
    "profitability": PROFITABILITY,
    "how profitable": PROFITABILITY,
    "COGS": "Cost",
    "expenses": "Cost",
    "cost of goods": "Cost",
    "price": "Unit_Price",
    "unit price": "Unit_Price",
    "units": "Quantity",
    "items sold": "Quantity",
    "volume": "Quantity",
    "markdown": "Discount",
    "promo": "Discount",
    "promotion": "Discount",
    "rebate": "Discount",
    "nation": "Country",
    "market": "Country",
    "area": "Region",
    "continent": "Region",
    "territory": "Region",
    "zone": "Region",
    "department": "Category",
    "product line": "Category",
    "subcategory": "Sub_Category",
    "product type": "Sub_Category",
    "item": "Product_Name",
    "SKU": "Product_Name",
    "product": "Product_Name",
    "tier": "Customer_Segment",
    "customer type": "Customer_Segment",
    "loyalty level": "Customer_Segment",
    "sex": "Customer_Gender",
    "delivery time": "Shipping_Days",
    "lead time": "Shipping_Days",
    "transit time": "Shipping_Days",
    "freight": "Shipping_Cost",
    "postage": "Shipping_Cost",
    "delivery fee": "Shipping_Cost",
    "courier": "Shipping_Method",
    "delivery option": "Shipping_Method",
    "shipping type": "Shipping_Method",
    "payment type": "Payment_Method",
    "how customers paid": "Payment_Method",
    "returns": "Order_Status",
    "cancellations": "Order_Status",
    "refunds": "Order_Status",
    "order outcome": "Order_Status",
    "when": "Order_Date",
    "date": "Order_Date",
    "period": "Order_Date",
    "realised sales": "Revenue with Is_Realised == True",
    "completed sales": "Revenue with Is_Realised == True",
}


def synonyms_as_text() -> str:
    """Render the synonyms compactly, grouping terms that map to the same target.

    Returns:
        One line per target, e.g. "sales/turnover/income/takings -> Revenue".
    """
    grouped: dict[str, list[str]] = {}
    for term, target in SYNONYMS.items():
        grouped.setdefault(target, []).append(term)
    return "\n".join(f"{'/'.join(terms)} -> {target}" for target, terms in grouped.items())
