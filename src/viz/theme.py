"""One visual theme for every chart: palette, fixed colours per Region / Category, layout and hover formats.

Every chart function in src.viz calls style_figure() so titles, axis titles, fonts, margins,
legends and hover behaviour look the same across the app.
"""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go

# Colour-blind-safe qualitative sequence and one sequential scale for the whole app.
QUALITATIVE: list[str] = list(px.colors.qualitative.Safe)
SEQUENTIAL: str = "Blues"
DIVERGING: str = "RdBu"  # used only for signed values centred on 0 (correlations)
ACCENT: str = QUALITATIVE[0]
SECONDARY: str = QUALITATIVE[1]

REGIONS: tuple[str, ...] = ("Asia", "Europe", "Middle East", "North America")
CATEGORIES: tuple[str, ...] = ("Beauty & Health", "Books & Media", "Clothing", "Electronics", "Home & Kitchen")

# Fixed colours: the same Region / Category is always the same colour in every chart.
REGION_COLORS: dict[str, str] = {name: QUALITATIVE[i] for i, name in enumerate(REGIONS)}
CATEGORY_COLORS: dict[str, str] = {name: QUALITATIVE[4 + i] for i, name in enumerate(CATEGORIES)}

# Hover number formats (d3-format): money with thousands separators and 2 dp, percentages 1 dp.
MONEY_FMT: str = ":,.2f"
PCT_FMT: str = ":.1f"
COUNT_FMT: str = ":,"

FONT_FAMILY: str = "Inter, Segoe UI, Helvetica, Arial, sans-serif"
TEXT_COLOR: str = "#1F2937"
MUTED_COLOR: str = "#6B7280"
EMPTY_MESSAGE: str = "No data for these filters"

# Friendly display names for every column (or derived field) shown in a chart.
LABELS: dict[str, str] = {
    "Order_Date": "Order date",
    "Month": "Month",
    "Year": "Year",
    "Quarter": "Quarter",
    "Year_Quarter": "Quarter",
    "Year_Month": "Month",
    "Region": "Region",
    "Country": "Country",
    "Category": "Category",
    "Sub_Category": "Sub-category",
    "Product_Name": "Product",
    "Customer_Segment": "Customer segment",
    "Order_Status": "Order status",
    "Shipping_Method": "Shipping method",
    "Unit_Price": "Unit price (USD)",
    "Quantity": "Quantity",
    "Discount": "Discount",
    "Revenue": "Revenue (USD)",
    "Cost": "Cost (USD)",
    "Profit": "Profit (USD)",
    "Profit_Margin_%": "Profit margin (%)",
    "Margin_%": "Profit margin (%)",
    "Shipping_Cost": "Shipping cost (USD)",
    "Shipping_Days": "Shipping days",
    "Orders": "Orders",
}


def label(col: str | None) -> str:
    """Return the friendly display name of a column.

    Args:
        col: Column name as in the CSV header (e.g. "Profit_Margin_%"); may be None.

    Returns:
        The name from LABELS, or the column with underscores replaced by spaces; "" for None.
    """
    if not col:
        return ""
    return LABELS.get(col, col.replace("_", " "))


def short_label(col: str | None) -> str:
    """Friendly name without the unit in brackets, for use inside sentences such as titles.

    Args:
        col: Column name; may be None.

    Returns:
        label(col) with a trailing " (USD)" or " (%)" removed, first letter kept as is.
    """
    return label(col).removesuffix(" (USD)").removesuffix(" (%)")


def mpl_color(color: str) -> tuple[float, float, float] | str:
    """Convert a theme colour to a value Matplotlib accepts (Plotly's "rgb(r, g, b)" -> RGB floats 0-1).

    Args:
        color: A colour from this module, e.g. QUALITATIVE[0] ("rgb(136, 204, 238)") or "#1F2937".

    Returns:
        An (r, g, b) tuple for "rgb(...)" strings; any other colour string unchanged.
    """
    if color.startswith("rgb(") and color.endswith(")"):
        r, g, b = (int(part) / 255 for part in color[4:-1].split(","))
        return (r, g, b)
    return color


def rgb255(color: str) -> tuple[int, int, int]:
    """Convert a theme colour ("rgb(r, g, b)" or "#RRGGBB") to 0-255 integers for PDF/Word exporters.

    Args:
        color: A colour from this module.

    Returns:
        (r, g, b) integers.
    """
    rgb = mpl_color(color)
    if isinstance(rgb, tuple):
        return (round(rgb[0] * 255), round(rgb[1] * 255), round(rgb[2] * 255))
    hex_digits = color.lstrip("#")
    return (int(hex_digits[0:2], 16), int(hex_digits[2:4], 16), int(hex_digits[4:6], 16))


def color_map_for(column: str | None) -> dict[str, str] | None:
    """Return the fixed colour map for a column, if it has one.

    Args:
        column: Column used for colour, e.g. "Region" or "Category"; may be None.

    Returns:
        A value -> colour dict for Region and Category, otherwise None.
    """
    return {"Region": REGION_COLORS, "Category": CATEGORY_COLORS}.get(column or "")


def style_figure(
    fig: go.Figure,
    title: str,
    x_title: str | None = None,
    y_title: str | None = None,
    *,
    hovermode: str = "closest",
) -> go.Figure:
    """Apply the shared layout to a figure (title, axis titles, font, template, margins, legend, hover).

    Args:
        fig: The figure to style (modified in place).
        title: Chart title.
        x_title: X-axis title; None leaves the axis title unchanged.
        y_title: Y-axis title; None leaves the axis title unchanged.
        hovermode: Plotly hovermode, "closest" by default ("x unified" suits time series).

    Returns:
        The same figure, for chaining.
    """
    fig.update_layout(
        title={"text": title, "x": 0.0, "xanchor": "left", "font": {"size": 18}},
        template="plotly_white",
        font={"family": FONT_FAMILY, "size": 13, "color": TEXT_COLOR},
        margin={"l": 60, "r": 30, "t": 90, "b": 50},
        # Horizontal legend above the plot with NO legend title: a title such as "Region" collided with the
        # chart title, and the axis title or chart title already names the split column.
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0,
                "title": {"text": ""}},
        hovermode=hovermode,
        hoverlabel={"font": {"family": FONT_FAMILY}},
        colorway=QUALITATIVE,
    )
    if x_title is not None:
        fig.update_xaxes(title_text=x_title)
    if y_title is not None:
        fig.update_layout(yaxis_title_text=y_title)  # primary axis only; a secondary axis keeps its own title
    return fig


def empty_figure(title: str, message: str = EMPTY_MESSAGE) -> go.Figure:
    """Build a styled placeholder figure with a centred message and hidden axes.

    Args:
        title: Chart title.
        message: Text shown in the middle of the chart.

    Returns:
        A Figure with no traces and one annotation.
    """
    fig = go.Figure()
    fig.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                       font={"size": 16, "color": MUTED_COLOR})
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return style_figure(fig, title)
