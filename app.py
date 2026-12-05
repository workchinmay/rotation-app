import pandas as pd
import streamlit as st

import rrg

st.set_page_config(page_title="Sector Rotation")
st.title("Sector Rotation Graph")
st.caption("Approximation, not the original RRG formulas. Data may be delayed. Not investment advice.")

period = st.radio("View", ["Weekly", "Daily"], horizontal=True)
rrg.TAIL = st.slider("Tail length", 3, 15, 6)
upload = st.file_uploader("Optional: your own CSV (Date, NIFTY, then one column per stock)", type="csv")


@st.cache_data(ttl=900, show_spinner="Downloading prices...")
def fetch():
    return rrg.download()


if st.button("Refresh prices"):
    fetch.clear()

try:
    prices = pd.read_csv(upload, index_col=0, parse_dates=True) if upload else fetch()
    prices = prices.sort_index().dropna(subset=[rrg.BENCHMARK])
    if prices.empty:
        raise ValueError("No NIFTY data received.")
    names = [c for c in prices.columns if c != rrg.BENCHMARK]
    chosen = st.multiselect("Show", names, default=names)
    last_date = prices.index[-1]
    daily = period == "Daily"
    if not daily:
        prices = prices.resample("W-FRI").last().dropna(subset=[rrg.BENCHMARK])
    ratio, momentum = rrg.rrg(prices[[rrg.BENCHMARK] + chosen])
    fig, points, skipped = rrg.plot(ratio, momentum, daily, last_date)
    st.pyplot(fig)
    st.dataframe(pd.DataFrame(
        [(n, round(x, 2), round(y, 2), rrg.quadrant(x, y)) for n, (x, y) in points.items()],
        columns=["Name", "Strength", "Momentum", "Quadrant"]), hide_index=True)
    if skipped:
        st.warning("Skipped (missing data): " + ", ".join(skipped))
except Exception as e:
    st.error(f"Could not draw the graph: {e}")
