from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from utils import metrics as m
from utils.preprocessing import resolve_cols, min_max

MAX_POINTS = 50_000
TEMPLATE = "plotly_white"


def style(fig: go.Figure) -> go.Figure:
    fig.update_layout(template=TEMPLATE, margin=dict(l=40, r=20, t=60, b=40))
    return fig


def sample(df: pd.DataFrame, max_points: int = MAX_POINTS) -> pd.DataFrame:
    if len(df) <= max_points:
        return df
    return df.sample(max_points, random_state=0)


def downsample(df: pd.DataFrame, max_points: int = MAX_POINTS) -> pd.DataFrame:
    if len(df) <= max_points:
        return df
    step = -(-len(df) // max_points)
    return df.iloc[::step]


def line(df: pd.DataFrame, x: str, y: list[str] | str, title: str = "") -> go.Figure:
    y = [y] if isinstance(y, str) else list(y)
    resolve_cols(df, [x, *y])
    data = downsample(df[[x, *y]])
    return style(px.line(data, x=x, y=y, title=title, render_mode="webgl"))


def box(df: pd.DataFrame, cols: list[str] | None = None, title: str = "") -> go.Figure:
    cols = resolve_cols(df, cols, numeric_only=True)
    return style(px.box(sample(df[cols]), title=title))


def hist(df: pd.DataFrame, col: str, bins: int = 50, title: str = "") -> go.Figure:
    col = resolve_cols(df, [col], numeric_only=True)[0]
    return style(px.histogram(sample(df[[col]]), x=col, nbins=bins, title=title))


def heatmap(df: pd.DataFrame, cols: list[str] | None = None, method: str = "pearson") -> go.Figure:
    fig = px.imshow(
        m.corr(df, cols, method),
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title=f"Correlação ({method})",
    )
    return style(fig)


def scatter(df: pd.DataFrame, x: str, y: str, method: str = "pearson") -> go.Figure:
    cols = resolve_cols(df, [x, y], numeric_only=True)
    data = df[cols].dropna()
    if len(data) < 2:
        raise ValueError("Dados insuficientes para o gráfico de dispersão")

    r = data[x].corr(data[y], method=method)
    slope, intercept = np.polyfit(data[x], data[y], 1)
    xs = np.array([data[x].min(), data[x].max()])

    fig = px.scatter(sample(data), x=x, y=y, opacity=0.5, render_mode="webgl")
    fig.add_trace(go.Scatter(x=xs, y=slope * xs + intercept, mode="lines", name="ajuste linear"))
    fig.update_layout(title=f"{y} x {x} ({method} = {r:.2f})")
    return style(fig)


def line_pair(
    df: pd.DataFrame,
    a: str,
    b: str,
    x: str | None = None,
    normalize: bool = True,
) -> go.Figure:
    cols = resolve_cols(df, [a, b], numeric_only=True)
    if x is not None:
        resolve_cols(df, [x])

    frame = df[cols].copy()
    if normalize:
        frame = min_max(frame, cols)

    xname = x or "índice"
    frame[xname] = df[x] if x else df.index
    frame = downsample(frame)

    fig = px.line(frame, x=xname, y=cols, render_mode="webgl")
    fig.update_layout(
        title=f"{a} e {b}" + (" (normalizadas)" if normalize else ""),
        yaxis_title="valor normalizado" if normalize else "valor",
    )
    return style(fig)


def top_pairs(
    df: pd.DataFrame,
    cols: list[str] | None = None,
    method: str = "pearson",
    n: int = 5,
) -> list[tuple[str, str, float]]:
    ranking = m.rank_corr(df, cols, method).head(n)
    return [(a, b, r) for (a, b), r in ranking.items()]


def correlation_report(
    df: pd.DataFrame,
    cols: list[str] | None = None,
    method: str = "pearson",
    n: int = 3,
    kind: str = "scatter",
    x: str | None = None,
) -> dict[str, go.Figure]:
    if kind not in ("scatter", "line"):
        raise ValueError(f"Tipo inválido: '{kind}'. Opções: ['scatter', 'line']")

    figs = {"heatmap": heatmap(df, cols, method)}
    for a, b, r in top_pairs(df, cols, method, n):
        name = f"{a} x {b} ({r:.2f})"
        figs[name] = scatter(df, a, b, method) if kind == "scatter" else line_pair(df, a, b, x)
    return figs


PLOT_TYPES = {
    "line": line,
    "box": box,
    "hist": hist,
    "heatmap": heatmap,
    "scatter": scatter,
    "line_pair": line_pair,
}


def plot(kind: str, df: pd.DataFrame, **kwargs) -> go.Figure:
    func = PLOT_TYPES.get(kind)
    if func is None:
        raise ValueError(f"Gráfico inválido: '{kind}'. Opções: {list(PLOT_TYPES)}")
    return func(df, **kwargs)


def save_fig(fig: go.Figure, path: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(p)