import sqlite3
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).parent
DB_PATH = APP_DIR / "geo_money.db"

# -----------------------------
# GEO MONEY - personal finance MVP
# -----------------------------
st.set_page_config(
    page_title="GEO MONEY",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: Inter, sans-serif; }
    .stApp { background: radial-gradient(circle at 15% 0%, #172b45 0%, #0b1220 42%, #080d17 100%); color: #edf4ff; }
    [data-testid="stSidebar"] { background: #0b1422; border-right: 1px solid #23344b; }
    [data-testid="stHeader"] { background: rgba(8,13,23,0.85); }
    .geo-kicker { color:#8da8c7; font-size:0.78rem; letter-spacing:0.18em; font-weight:700; }
    .geo-title { color:#f2f7ff; font-size:2.1rem; font-weight:800; letter-spacing:0.06em; margin:0; }
    .geo-sub { color:#9bb0c9; margin-top:0.15rem; }
    .metric-card { background:linear-gradient(145deg, rgba(25,43,66,.96), rgba(13,24,39,.96)); border:1px solid #2b405a; border-radius:16px; padding:18px 20px; min-height:112px; }
    .metric-label { color:#9eb3cd; font-size:.82rem; margin-bottom:8px; }
    .metric-value { color:#f4f8ff; font-size:1.75rem; font-weight:800; line-height:1.2; }
    .metric-note { color:#8fa6c1; font-size:.75rem; margin-top:7px; }
    .section-head { color:#eaf2ff; font-size:1.1rem; font-weight:700; margin: .4rem 0 .7rem 0; }
    .gold { color:#e5c47b; }
    div[data-testid="stForm"] { background:rgba(18,31,49,.75); border:1px solid #2b405a; padding:16px; border-radius:14px; }
    .stButton button, .stFormSubmitButton button { border-radius:10px; font-weight:700; }
    </style>
    """,
    unsafe_allow_html=True,
)

MONTHLY_PLAN = {
    "NISA積立": 60000,
    "現金貯金（給料から）": 40000,
    "水道・電気": 25000,
    "通信費": 13000,
    "生命保険": 5000,
    "ガソリン": 15000,
    "子どもの習い事": 10000,
    "サブスク": 2000,
    "食費・外食・日用品・衣服": 100000,
    "競馬": 20000,
}
CATEGORIES = list(MONTHLY_PLAN.keys()) + [
    "医療・薬", "教育・学校", "車・交通", "家具・家電", "交際・レジャー", "その他"
]
ASSET_CATEGORIES = ["NISA積立", "現金貯金（給料から）", "子ども用資金（児童手当）", "ボーナス貯金"]
TYPE_OPTIONS = ["生活支出", "貯蓄・投資", "臨時収入"]

def connect():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tx_date TEXT NOT NULL,
            tx_type TEXT NOT NULL,
            category TEXT NOT NULL,
            amount INTEGER NOT NULL,
            memo TEXT DEFAULT ''
        )
    """)
    conn.commit()
    return conn

conn = connect()

def yen(n):
    return f"¥{int(n):,}"

def load_transactions():
    return pd.read_sql_query(
        "SELECT id, tx_date, tx_type, category, amount, memo FROM transactions ORDER BY tx_date DESC, id DESC",
        conn
    )

def add_transaction(tx_date, tx_type, category, amount, memo):
    conn.execute(
        "INSERT INTO transactions (tx_date, tx_type, category, amount, memo) VALUES (?, ?, ?, ?, ?)",
        (tx_date.isoformat(), tx_type, category, int(amount), memo.strip())
    )
    conn.commit()

def delete_transaction(tx_id):
    conn.execute("DELETE FROM transactions WHERE id = ?", (int(tx_id),))
    conn.commit()

today = date.today()
default_month = today.strftime("%Y-%m")

with st.sidebar:
    st.markdown('<div class="geo-kicker">PERSONAL FINANCE SYSTEM</div>', unsafe_allow_html=True)
    st.markdown('<div class="geo-title" style="font-size:1.5rem">GEO MONEY</div>', unsafe_allow_html=True)
    st.caption("家計を見える化して、資産形成を続ける。")
    page = st.radio("MENU", ["ダッシュボード", "収支を入力", "明細・修正", "年間プラン"])
    st.divider()
    selected_month = st.text_input("表示する月（YYYY-MM）", value=default_month)
    if len(selected_month) != 7 or selected_month[4] != "-":
        st.warning("月は YYYY-MM 形式で入力してください。")
        selected_month = default_month

df = load_transactions()
month_df = df[df["tx_date"].str.startswith(selected_month)] if not df.empty else df.copy()

st.markdown('<div class="geo-kicker">GEO FINANCIAL CONTROL</div>', unsafe_allow_html=True)
st.markdown('<div class="geo-title">GEO MONEY</div>', unsafe_allow_html=True)
st.markdown('<div class="geo-sub">毎月の収支と、家族の未来のための資産形成を管理。</div>', unsafe_allow_html=True)
st.write("")

if page == "ダッシュボード":
    living = int(month_df.loc[month_df.tx_type == "生活支出", "amount"].sum()) if not month_df.empty else 0
    saving = int(month_df.loc[month_df.tx_type == "貯蓄・投資", "amount"].sum()) if not month_df.empty else 0
    extra_income = int(month_df.loc[month_df.tx_type == "臨時収入", "amount"].sum()) if not month_df.empty else 0
    budgeted = sum(MONTHLY_PLAN.values())
    remaining = 300000 - budgeted

    c1, c2, c3, c4 = st.columns(4)
    cards = [
        ("手取り月収（基準）", yen(300000), "住宅ローン・車保険控除後"),
        ("登録した生活支出", yen(living), "入力した実績"),
        ("登録した貯蓄・投資", yen(saving), "NISA・現金貯金など"),
        ("予算上の予備費", yen(remaining), "月次計画ベース"),
    ]
    for col, (label, value, note) in zip([c1,c2,c3,c4], cards):
        with col:
            st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown('<div class="section-head">今月の予算と実績</div>', unsafe_allow_html=True)
        rows = []
        for category, budget in MONTHLY_PLAN.items():
            actual = int(month_df.loc[month_df.category == category, "amount"].sum()) if not month_df.empty else 0
            rows.append({"項目": category, "予算": budget, "実績": actual, "残り": budget - actual})
        budget_df = pd.DataFrame(rows)
        st.dataframe(
            budget_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "予算": st.column_config.NumberColumn(format="¥%d"),
                "実績": st.column_config.NumberColumn(format="¥%d"),
                "残り": st.column_config.NumberColumn(format="¥%d"),
            },
        )
        st.caption("予算は現在の家計プラン。実績は「収支を入力」から登録した金額です。")
    with right:
        st.markdown('<div class="section-head">今月の支出内訳</div>', unsafe_allow_html=True)
        expense_df = month_df[month_df.tx_type == "生活支出"] if not month_df.empty else pd.DataFrame()
        if not expense_df.empty:
            chart = expense_df.groupby("category", as_index=False)["amount"].sum().sort_values("amount", ascending=False)
            st.bar_chart(chart.set_index("category"))
        else:
            st.info("まだ実績がありません。支出を入力するとグラフが表示されます。")
        st.markdown('<div class="section-head">資産形成の基本ルール</div>', unsafe_allow_html=True)
        st.markdown("""
        - **NISA：月60,000円を継続**
        - 現金貯金：月40,000円
        - 児童手当：月50,000円を子ども用に確保
        - ボーナス貯金：年間400,000円
        - 競馬：月20,000円＋ボーナス分、年間280,000円以内
        """)

elif page == "収支を入力":
    st.markdown('<div class="section-head">新しい明細を登録</div>', unsafe_allow_html=True)
    st.caption("日々の支出、貯蓄・投資、臨時収入を記録できます。金額は円単位です。")
    with st.form("add_transaction_form", clear_on_submit=True):
        col1, col2 = st.columns(2)
        tx_date = col1.date_input("日付", value=today)
        tx_type = col2.selectbox("種類", TYPE_OPTIONS)
        if tx_type == "生活支出":
            category_options = CATEGORIES
        elif tx_type == "貯蓄・投資":
            category_options = ASSET_CATEGORIES
        else:
            category_options = ["給与", "児童手当", "ボーナス", "その他収入"]
        category = st.selectbox("項目", category_options)
        amount = st.number_input("金額（円）", min_value=1, max_value=10000000, value=1000, step=500)
        memo = st.text_input("メモ（任意）", placeholder="例：スーパー、電気代、NISA積立など")
        submitted = st.form_submit_button("この内容で登録", use_container_width=True)
        if submitted:
            add_transaction(tx_date, tx_type, category, amount, memo)
            st.success(f"{yen(amount)} を登録しました。")
            st.rerun()

elif page == "明細・修正":
    st.markdown('<div class="section-head">登録済み明細</div>', unsafe_allow_html=True)
    if df.empty:
        st.info("まだ明細がありません。")
    else:
        st.dataframe(
            df.drop(columns=["id"]),
            use_container_width=True,
            hide_index=True,
            column_config={"amount": st.column_config.NumberColumn("金額", format="¥%d")},
        )
        st.markdown('<div class="section-head">明細を削除</div>', unsafe_allow_html=True)
        options = {
            f'{row.tx_date}｜{row.tx_type}｜{row.category}｜{yen(row.amount)}｜{row.memo}': int(row.id)
            for row in df.itertuples()
        }
        selected_label = st.selectbox("削除する明細", list(options.keys()))
        if st.button("選択した明細を削除", type="secondary"):
            delete_transaction(options[selected_label])
            st.success("明細を削除しました。")
            st.rerun()

elif page == "年間プラン":
    st.markdown('<div class="section-head">年間資産形成プラン</div>', unsafe_allow_html=True)
    plan = pd.DataFrame([
        ["NISA積立", 60000, 720000, "長期投資"],
        ["給料からの現金貯金", 40000, 480000, "毎月の自動振込"],
        ["児童手当", 50000, 600000, "子ども用口座で管理"],
        ["ボーナス貯金", 0, 400000, "20万円 × 年2回"],
    ], columns=["項目", "月額目安", "年間目標", "メモ"])
    st.dataframe(
        plan,
        use_container_width=True,
        hide_index=True,
        column_config={
            "月額目安": st.column_config.NumberColumn(format="¥%d"),
            "年間目標": st.column_config.NumberColumn(format="¥%d"),
        },
    )
    st.markdown("""
    <div class="metric-card">
      <div class="metric-label">年間資産形成目標</div>
      <div class="metric-value">¥2,200,000</div>
      <div class="metric-note">現金貯金 ¥1,480,000 ＋ NISA積立 ¥720,000（運用益を除く）</div>
    </div>
    """, unsafe_allow_html=True)
    st.write("")
    st.markdown('<div class="section-head">ボーナスの配分ルール（1回あたり）</div>', unsafe_allow_html=True)
    bonus = pd.DataFrame([
        ["現金貯金", 200000],
        ["自由費", 100000],
        ["競馬予算", 20000],
        ["固定資産税", 30000],
    ], columns=["項目", "金額"])
    st.dataframe(bonus, use_container_width=True, hide_index=True,
                 column_config={"金額": st.column_config.NumberColumn(format="¥%d")})
    st.caption("ボーナスの手取り自由枠35万円を想定した配分です。実際の支給額に応じて見直してください。")

st.divider()
st.caption("GEO MONEY MVP | データはこのアプリと同じフォルダの geo_money.db に保存されます。定期的にバックアップしてください。")
