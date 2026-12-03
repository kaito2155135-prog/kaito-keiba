import sqlite3
import math
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st


# =====================================================
# CONFIG
# =====================================================

APP_DIR = Path(__file__).parent
DB_PATH = APP_DIR / "geo_money.db"

st.set_page_config(
    page_title="GEO MONEY",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =====================================================
# DESIGN
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: Inter, sans-serif; }
.stApp { background: radial-gradient(circle at 15% 0%, #172b45 0%, #0b1220 42%, #080d17 100%); color: #edf4ff; }
[data-testid="stSidebar"] { background: #0b1422; border-right: 1px solid #23344b; }
[data-testid="stHeader"] { background: rgba(8,13,23,0.85); }
.geo-kicker { color:#8da8c7; font-size:.78rem; letter-spacing:.18em; font-weight:700; }
.geo-title { color:#f2f7ff; font-size:2.1rem; font-weight:800; letter-spacing:.06em; margin:0; }
.geo-sub { color:#9bb0c9; margin-top:.15rem; }
.metric-card { background:linear-gradient(145deg,rgba(25,43,66,.96),rgba(13,24,39,.96)); border:1px solid #2b405a; border-radius:16px; padding:18px 20px; min-height:112px; }
.metric-label { color:#9eb3cd; font-size:.82rem; margin-bottom:8px; }
.metric-value { color:#f4f8ff; font-size:1.65rem; font-weight:800; line-height:1.2; }
.metric-note { color:#8fa6c1; font-size:.75rem; margin-top:7px; }
.section-head { color:#eaf2ff; font-size:1.1rem; font-weight:700; margin:.4rem 0 .7rem; }
div[data-testid="stForm"] { background:rgba(18,31,49,.75); border:1px solid #2b405a; padding:16px; border-radius:14px; }
.stButton button, .stFormSubmitButton button { border-radius:10px; font-weight:700; }
</style>
""", unsafe_allow_html=True)


# =====================================================
# DATABASE / MIGRATION
# =====================================================

def connect():
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tx_date TEXT NOT NULL,
            tx_type TEXT NOT NULL,
            category TEXT NOT NULL,
            amount INTEGER NOT NULL,
            memo TEXT DEFAULT ''
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS monthly_income (
            month TEXT PRIMARY KEY,
            amount INTEGER NOT NULL
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS bonus_income (
            year INTEGER NOT NULL,
            month INTEGER NOT NULL CHECK(month IN (6, 12)),
            amount INTEGER NOT NULL,
            PRIMARY KEY(year, month)
        )
    """)
    defaults = {
        "take_home": 270000, "annual_target": 2000000,
        "start_year": 2026, "start_month": 12,
        "nisa_monthly": 60000, "child_monthly": 50000,
        "bonus_savings": 200000, "bonus_count": 2,
        "year_end_refund": 244460, "horse_monthly": 15000,
        "water_electricity": 25000, "communication": 13000,
        "insurance": 5000, "gasoline": 15000, "lessons": 10000,
        "subscriptions": 2000, "food_daily": 95000,
        "bonus_tax": 30000, "bonus_free": 100000, "bonus_horse": 20000,
    }
    for key, value in defaults.items():
        con.execute(
            "INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)",
            (key, str(value))
        )
    con.commit()
    return con


conn = connect()


# =====================================================
# COMMON FUNCTIONS
# =====================================================

def yen(value):
    return f"¥{int(value):,}"


def get_settings():
    rows = conn.execute("SELECT key, value FROM settings").fetchall()
    return {key: int(value) for key, value in rows}


def save_setting(key, value):
    conn.execute("""
        INSERT INTO settings (key, value) VALUES (?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value
    """, (key, str(int(value))))
    conn.commit()


def get_monthly_income(month):
    row = conn.execute("SELECT amount FROM monthly_income WHERE month = ?", (month,)).fetchone()
    return int(row[0]) if row else settings["take_home"]


def save_monthly_income(month, amount):
    conn.execute("""
        INSERT INTO monthly_income (month, amount) VALUES (?, ?)
        ON CONFLICT(month) DO UPDATE SET amount = excluded.amount
    """, (month, int(amount)))
    conn.commit()


def get_bonus_income(year, month):
    row = conn.execute(
        "SELECT amount FROM bonus_income WHERE year = ? AND month = ?",
        (int(year), int(month))
    ).fetchone()
    return int(row[0]) if row else 0


def save_bonus_income(year, month, amount):
    conn.execute("""
        INSERT INTO bonus_income (year, month, amount) VALUES (?, ?, ?)
        ON CONFLICT(year, month) DO UPDATE SET amount = excluded.amount
    """, (int(year), int(month), int(amount)))
    conn.commit()


def load_transactions():
    return pd.read_sql_query("""
        SELECT id, tx_date, tx_type, category, amount, memo
        FROM transactions ORDER BY tx_date DESC, id DESC
    """, conn)


def add_transaction(tx_date, tx_type, category, amount, memo):
    conn.execute("""
        INSERT INTO transactions (tx_date, tx_type, category, amount, memo)
        VALUES (?, ?, ?, ?, ?)
    """, (tx_date.isoformat(), tx_type, category, int(amount), memo.strip()))
    conn.commit()


def delete_transaction(tx_id):
    conn.execute("DELETE FROM transactions WHERE id = ?", (int(tx_id),))
    conn.commit()


def get_month_transactions(month, all_df=None):
    data = all_df if all_df is not None else load_transactions()
    if data.empty:
        return data.copy()
    return data[data["tx_date"].str.startswith(month)].copy()


def sum_type(data, tx_type):
    if data.empty:
        return 0
    return int(data.loc[data["tx_type"] == tx_type, "amount"].sum())


def plan_months(start_year, start_month, count=12):
    """指定した開始年月からcountか月分のYYYY-MMリストを返す。"""
    result = []
    y, m = int(start_year), int(start_month)
    for _ in range(count):
        result.append(f"{y:04d}-{m:02d}")
        m += 1
        if m == 13:
            y += 1
            m = 1
    return result


def period_label(start_year, start_month):
    months = plan_months(start_year, start_month, 12)
    first = months[0]
    last = months[-1]
    return f"{first[:4]}年{int(first[5:])}月〜{last[:4]}年{int(last[5:])}月"


def calculate_plan(s):
    # 計画開始月から12か月間の目標として算出
    nisa_annual = s["nisa_monthly"] * 12
    child_annual = s["child_monthly"] * 12
    bonus_annual = s["bonus_savings"] * s["bonus_count"]
    remaining_target = max(0, s["annual_target"] - nisa_annual - child_annual - bonus_annual)
    salary_savings_annual = max(0, remaining_target - s["year_end_refund"])
    monthly_salary_savings = math.ceil(salary_savings_annual / 12)
    return {
        "nisa_annual": nisa_annual,
        "child_annual": child_annual,
        "bonus_annual": bonus_annual,
        "salary_savings_annual": salary_savings_annual,
        "monthly_salary_savings": monthly_salary_savings,
        "remaining_target": remaining_target,
        "refund_surplus": max(0, s["year_end_refund"] - remaining_target),
    }


def monthly_budget(s, plan):
    return {
        "NISA積立": s["nisa_monthly"],
        "現金貯金（給料から）": plan["monthly_salary_savings"],
        "水道・電気": s["water_electricity"],
        "通信費": s["communication"],
        "生命保険": s["insurance"],
        "ガソリン": s["gasoline"],
        "子どもの習い事": s["lessons"],
        "サブスク": s["subscriptions"],
        "食費・外食・日用品・衣服": s["food_daily"],
        "競馬": s["horse_monthly"],
    }


def month_income_summary(month, data=None):
    year = int(month[:4])
    month_num = int(month[5:7])
    salary = get_monthly_income(month)
    child_allowance = settings["child_monthly"]
    bonus = get_bonus_income(year, month_num) if month_num in (6, 12) else 0
    tx = get_month_transactions(month, data)
    irregular = sum_type(tx, "臨時収入")
    return {
        "salary": salary, "child_allowance": child_allowance,
        "bonus": bonus, "irregular": irregular,
        "total": salary + child_allowance + bonus + irregular,
    }


def get_period_data(start_year, start_month, transactions):
    """12か月分の月別収支と期間合計を作る。"""
    months = plan_months(start_year, start_month, 12)
    rows = []
    for month_key in months:
        m_income = month_income_summary(month_key, transactions)
        m_data = get_month_transactions(month_key, transactions)
        m_expense = sum_type(m_data, "生活支出")
        m_asset = sum_type(m_data, "貯蓄・投資")
        rows.append({
            "月": month_key,
            "収入": m_income["total"],
            "生活支出": m_expense,
            "投資・貯金": m_asset,
            "残額": m_income["total"] - m_expense - m_asset,
        })
    return pd.DataFrame(rows)


# =====================================================
# SETTINGS / CONSTANTS
# =====================================================

settings = get_settings()
plan = calculate_plan(settings)
MONTHLY_PLAN = monthly_budget(settings, plan)

EXPENSE_CATEGORIES = list(MONTHLY_PLAN.keys()) + [
    "医療・薬", "教育・学校", "車・交通", "家具・家電",
    "交際・レジャー", "旅行・帰省", "その他",
]
ASSET_CATEGORIES = [
    "NISA積立", "現金貯金（給料から）", "子ども用資金",
    "ボーナス貯金", "その他貯金", "その他投資",
]


# =====================================================
# SIDEBAR
# =====================================================

today = date.today()
default_month = today.strftime("%Y-%m")

with st.sidebar:
    st.markdown('<div class="geo-kicker">PERSONAL FINANCE SYSTEM</div>', unsafe_allow_html=True)
    st.markdown('<div class="geo-title" style="font-size:1.5rem">GEO MONEY</div>', unsafe_allow_html=True)
    st.caption("家計を見える化して、資産形成を続ける。")
    page = st.radio(
        "MENU",
        ["ダッシュボード", "収入管理", "支出・貯蓄入力", "明細・修正", "年間分析", "設定"]
    )
    st.divider()
    selected_month = st.text_input("表示する月（YYYY-MM）", value=default_month)
    try:
        parsed_month = date(int(selected_month[:4]), int(selected_month[5:7]), 1)
        valid_month = len(selected_month) == 7 and selected_month[4] == "-"
    except (ValueError, TypeError, IndexError):
        valid_month = False
    if not valid_month:
        st.warning("月は YYYY-MM 形式で入力してください。")
        selected_month = default_month

# 設定された計画開始年月を基準にする
period_start_year = settings["start_year"]
period_start_month = settings["start_month"]
current_period_months = plan_months(period_start_year, period_start_month, 12)
current_period_label = period_label(period_start_year, period_start_month)


# =====================================================
# GLOBAL DATA
# =====================================================

df = load_transactions()
month_df = get_month_transactions(selected_month, df)
income = month_income_summary(selected_month, df)
current_income = income["total"]
living = sum_type(month_df, "生活支出")
saving = sum_type(month_df, "貯蓄・投資")
monthly_balance = current_income - living - saving

st.markdown('<div class="geo-kicker">GEO FINANCIAL CONTROL</div>', unsafe_allow_html=True)
st.markdown('<div class="geo-title">GEO MONEY</div>', unsafe_allow_html=True)
st.markdown('<div class="geo-sub">毎月の収入・支出・投資・貯金を一元管理。</div>', unsafe_allow_html=True)
st.write("")


# =====================================================
# DASHBOARD
# =====================================================

if page == "ダッシュボード":
    st.markdown('<div class="section-head">月間キャッシュフロー</div>', unsafe_allow_html=True)
    st.caption(f"表示中：{selected_month}｜給与・児童手当・ボーナス・臨時収入を合算")
    cards = [
        ("今月の収入合計", yen(current_income), "給与＋児童手当＋ボーナス＋臨時収入"),
        ("生活支出", yen(living), "登録した支出実績"),
        ("投資・貯金", yen(saving), "登録した資産形成実績"),
        ("今月の残額", yen(monthly_balance), "収入 − 生活支出 − 投資・貯金"),
    ]
    cols = st.columns(4)
    for col, (label, value, note) in zip(cols, cards):
        with col:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">{label}</div>'
                f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
                unsafe_allow_html=True
            )

    st.write("")
    a, b = st.columns([1, 1])
    with a:
        st.markdown('<div class="section-head">今月の収入内訳</div>', unsafe_allow_html=True)
        income_df = pd.DataFrame([
            ["給与手取り", income["salary"]],
            ["児童手当（月平均設定）", income["child_allowance"]],
            ["ボーナス", income["bonus"]],
            ["臨時収入", income["irregular"]],
        ], columns=["収入項目", "金額"])
        st.dataframe(income_df, use_container_width=True, hide_index=True,
                     column_config={"金額": st.column_config.NumberColumn(format="¥%d")})
        st.markdown('<div class="section-head">今月の資産形成</div>', unsafe_allow_html=True)
        asset_df = (
            month_df[month_df["tx_type"] == "貯蓄・投資"].groupby("category", as_index=False)["amount"].sum()
            if not month_df.empty else pd.DataFrame(columns=["category", "amount"])
        )
        if not asset_df.empty:
            asset_df.columns = ["投資・貯金項目", "金額"]
            st.dataframe(asset_df, use_container_width=True, hide_index=True,
                         column_config={"金額": st.column_config.NumberColumn(format="¥%d")})
        else:
            st.info("投資・貯金の実績はまだありません。")

    with b:
        st.markdown('<div class="section-head">今月の支出内訳</div>', unsafe_allow_html=True)
        expense_df = (
            month_df[month_df["tx_type"] == "生活支出"].groupby("category", as_index=False)["amount"].sum().sort_values("amount", ascending=False)
            if not month_df.empty else pd.DataFrame()
        )
        if not expense_df.empty:
            st.bar_chart(expense_df.set_index("category"))
        else:
            st.info("生活支出の実績はまだありません。")
        st.markdown('<div class="section-head">月間予算と実績</div>', unsafe_allow_html=True)
        rows = []
        for category, budget in MONTHLY_PLAN.items():
            tx_kind = "貯蓄・投資" if category in ("NISA積立", "現金貯金（給料から）") else "生活支出"
            actual = int(month_df.loc[
                (month_df["tx_type"] == tx_kind) & (month_df["category"] == category), "amount"
            ].sum()) if not month_df.empty else 0
            rows.append({"項目": category, "予算目安": budget, "実績": actual, "予算残": budget - actual})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True,
                     column_config={
                         "予算目安": st.column_config.NumberColumn(format="¥%d"),
                         "実績": st.column_config.NumberColumn(format="¥%d"),
                         "予算残": st.column_config.NumberColumn(format="¥%d"),
                     })

    st.divider()
    st.markdown('<div class="section-head">12か月間の資産形成目安</div>', unsafe_allow_html=True)
    p1, p2, p3 = st.columns(3)
    p1.metric("NISA積立目標", yen(settings["nisa_monthly"]))
    p2.metric("給料からの現金貯金目標", yen(plan["monthly_salary_savings"]))
    p3.metric("児童手当・子ども用資金", yen(settings["child_monthly"]))
    st.caption(f"計画期間：{current_period_label}。目標額と実績額は別管理です。実際の投資・貯金は「支出・貯蓄入力」から登録してください。")


# =====================================================
# INCOME MANAGEMENT
# =====================================================

elif page == "収入管理":
    st.markdown('<div class="section-head">毎月の給与手取り</div>', unsafe_allow_html=True)
    st.caption("住宅ローン・車保険などが給与天引きされた後、実際に口座へ入る手取り額を入力。")
    with st.form("salary_form"):
        salary_amount = st.number_input(
            f"{selected_month} の給与手取り（円）", min_value=0, max_value=10000000,
            value=int(get_monthly_income(selected_month)), step=1000
        )
        salary_submit = st.form_submit_button("月給を保存", use_container_width=True)
    if salary_submit:
        save_monthly_income(selected_month, salary_amount)
        st.success(f"{selected_month} の給与手取りを保存しました。")
        st.rerun()

    st.divider()
    selected_year = int(selected_month[:4])
    st.markdown(f'<div class="section-head">{selected_year}年のボーナス手取り</div>', unsafe_allow_html=True)
    st.caption("6月・12月それぞれの実際の手取り額を入力。通常の月給とは別に集計します。")
    b1, b2 = st.columns(2)
    for col, bonus_month, label in [(b1, 6, "6月ボーナス"), (b2, 12, "12月ボーナス")]:
        with col:
            with st.form(f"bonus_form_{bonus_month}"):
                amount = st.number_input(
                    f"{label}（手取り・円）", min_value=0, max_value=20000000,
                    value=get_bonus_income(selected_year, bonus_month), step=10000,
                    key=f"bonus_input_{selected_year}_{bonus_month}"
                )
                submitted = st.form_submit_button(f"{label}を保存", use_container_width=True)
            if submitted:
                save_bonus_income(selected_year, bonus_month, amount)
                st.success(f"{label}を保存しました。")
                st.rerun()

    st.divider()
    st.markdown('<div class="section-head">ボーナスの配分シミュレーション</div>', unsafe_allow_html=True)
    st.caption("設定で決めた配分額を、入力したボーナス手取りから差し引いて残額を自動計算します。")
    for bonus_month, label in [(6, "6月"), (12, "12月")]:
        amount = get_bonus_income(selected_year, bonus_month)
        allocated_saving = settings["bonus_savings"]
        tax, free, horse = settings["bonus_tax"], settings["bonus_free"], settings["bonus_horse"]
        remainder = amount - (allocated_saving + tax + free + horse)
        st.markdown(f"**{label}ボーナス：{yen(amount)}**")
        alloc_df = pd.DataFrame([
            ["現金貯金", allocated_saving], ["固定資産税など", tax],
            ["自由費", free], ["競馬予算", horse], ["配分後の残額", remainder],
        ], columns=["配分項目", "金額"])
        st.dataframe(alloc_df, use_container_width=True, hide_index=True,
                     column_config={"金額": st.column_config.NumberColumn(format="¥%d")})
        if remainder < 0:
            st.warning(f"{label}ボーナスは配分予定額を {yen(abs(remainder))} 上回っています。配分設定を調整してください。")
        st.write("")
    st.divider()
    st.markdown('<div class="section-head">臨時収入</div>', unsafe_allow_html=True)
    st.caption("臨時収入は「支出・貯蓄入力」から、日付・金額・内容を登録できます。")


# =====================================================
# EXPENSE / SAVING / IRREGULAR INCOME ENTRY
# =====================================================

elif page == "支出・貯蓄入力":
    st.markdown('<div class="section-head">収入・支出・投資・貯金を登録</div>', unsafe_allow_html=True)
    st.caption("日々の支払い、NISA、現金貯金、臨時収入を記録します。")
    tx_type = st.selectbox("登録する種類", ["生活支出", "貯蓄・投資", "臨時収入"], key="entry_type")
    if tx_type == "生活支出":
        category_options = EXPENSE_CATEGORIES
        help_text = "食費、光熱費、日用品、競馬など実際に使った金額を入力。"
    elif tx_type == "貯蓄・投資":
        category_options = ASSET_CATEGORIES
        help_text = "NISA積立、子ども用口座への振込、現金貯金など実際に移した金額を入力。"
    else:
        category_options = ["臨時収入", "年末調整還付金", "その他収入"]
        help_text = "給与・児童手当・ボーナス以外に入ってきたお金を入力。"
    st.caption(help_text)
    with st.form("transaction_form", clear_on_submit=True):
        c1, c2 = st.columns(2)
        tx_date = c1.date_input("日付", value=today)
        category = c2.selectbox("項目", category_options)
        amount = st.number_input("金額（円）", min_value=1, max_value=100000000, value=1000, step=500)
        memo = st.text_input("メモ（任意）", placeholder="例：スーパー、電気代、NISA積立、臨時収入の内容")
        submitted = st.form_submit_button("登録する", use_container_width=True)
    if submitted:
        add_transaction(tx_date, tx_type, category, amount, memo)
        st.success(f"{yen(amount)} を登録しました。")
        st.rerun()


# =====================================================
# TRANSACTION LIST / DELETE
# =====================================================

elif page == "明細・修正":
    st.markdown('<div class="section-head">登録済み明細</div>', unsafe_allow_html=True)
    if df.empty:
        st.info("まだ明細がありません。")
    else:
        st.dataframe(df.drop(columns=["id"]), use_container_width=True, hide_index=True,
                     column_config={"amount": st.column_config.NumberColumn("金額", format="¥%d")})
        st.markdown('<div class="section-head">明細を削除</div>', unsafe_allow_html=True)
        options = {
            f"{row.tx_date}｜{row.tx_type}｜{row.category}｜{yen(row.amount)}｜{row.memo}": int(row.id)
            for row in df.itertuples()
        }
        selected_label = st.selectbox("削除する明細", list(options.keys()))
        if st.button("選択した明細を削除", type="secondary"):
            delete_transaction(options[selected_label])
            st.success("明細を削除しました。")
            st.rerun()


# =====================================================
# 12-MONTH PERIOD ANALYSIS (START MONTH -> 11 MONTHS LATER)
# =====================================================

elif page == "年間分析":
    st.markdown('<div class="section-head">12か月間の収支・資産形成</div>', unsafe_allow_html=True)
    st.caption("1月〜12月の暦年集計ではなく、設定した開始月から12か月間で集計します。")
    c1, c2 = st.columns(2)
    with c1:
        start_year = st.number_input(
            "計画開始年", min_value=2020, max_value=2100,
            value=int(settings["start_year"]), step=1, key="analysis_start_year"
        )
    with c2:
        start_month = st.selectbox(
            "計画開始月", list(range(1, 13)),
            index=int(settings["start_month"]) - 1, key="analysis_start_month"
        )
    start_year, start_month = int(start_year), int(start_month)
    months = plan_months(start_year, start_month, 12)
    period_name = period_label(start_year, start_month)

    # 12か月に含まれる取引だけを抽出
    if not df.empty:
        period_df = df[df["tx_date"].str[:7].isin(months)].copy()
    else:
        period_df = df.copy()

    expense_total = sum_type(period_df, "生活支出")
    asset_total = sum_type(period_df, "貯蓄・投資")
    irregular_total = sum_type(period_df, "臨時収入")

    salary_total = 0
    bonus_total = 0
    for month_key in months:
        salary_total += get_monthly_income(month_key)
        y, m = int(month_key[:4]), int(month_key[5:7])
        if m in (6, 12):
            bonus_total += get_bonus_income(y, m)

    # 児童手当は月平均設定×計画期間の12か月分
    child_total = settings["child_monthly"] * 12
    income_total = salary_total + bonus_total + child_total + irregular_total
    balance = income_total - expense_total - asset_total

    cards = [
        ("12か月間の収入", yen(income_total), "給与＋賞与＋児童手当＋臨時収入"),
        ("12か月間の生活支出", yen(expense_total), "期間内に登録した生活支出"),
        ("12か月間の投資・貯金", yen(asset_total), "期間内に登録した資産形成額"),
        ("12か月間の残額", yen(balance), "収入 − 生活支出 − 投資・貯金"),
    ]
    cols = st.columns(4)
    for col, (label, value, note) in zip(cols, cards):
        with col:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">{label}</div>'
                f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
                unsafe_allow_html=True
            )

    st.write("")
    st.markdown(f'<div class="section-head">{period_name}｜収入内訳</div>', unsafe_allow_html=True)
    source_df = pd.DataFrame([
        ["給与手取り（12か月分）", salary_total],
        ["6月・12月ボーナス（期間内）", bonus_total],
        ["児童手当（月額設定×12）", child_total],
        ["臨時収入", irregular_total],
    ], columns=["収入項目", "期間合計"])
    st.dataframe(source_df, use_container_width=True, hide_index=True,
                 column_config={"期間合計": st.column_config.NumberColumn(format="¥%d")})

    st.markdown('<div class="section-head">12か月間の投資・貯金内訳</div>', unsafe_allow_html=True)
    asset_df = (
        period_df[period_df["tx_type"] == "貯蓄・投資"].groupby("category", as_index=False)["amount"].sum().sort_values("amount", ascending=False)
        if not period_df.empty else pd.DataFrame(columns=["category", "amount"])
    )
    if not asset_df.empty:
        asset_df.columns = ["項目", "期間合計"]
        st.dataframe(asset_df, use_container_width=True, hide_index=True,
                     column_config={"期間合計": st.column_config.NumberColumn(format="¥%d")})
    else:
        st.info("この期間の投資・貯金実績はまだありません。")

    st.divider()
    st.markdown('<div class="section-head">12か月間の資産形成目標との比較</div>', unsafe_allow_html=True)
    target = settings["annual_target"]
    progress = asset_total
    st.metric("12か月間の資産形成目標", yen(target), delta=f"実績 {yen(progress)}")
    st.progress(min(1.0, progress / target) if target > 0 else 0.0)
    st.caption(f"計画期間：{period_name}｜目標まであと {yen(max(0, target - progress))}。実績は「貯蓄・投資」に登録した金額のみで集計します。")

    st.markdown('<div class="section-head">月別キャッシュフロー（12月始まり）</div>', unsafe_allow_html=True)
    monthly_rows = []
    for month_key in months:
        m_income = month_income_summary(month_key, df)
        m_data = get_month_transactions(month_key, df)
        m_expense = sum_type(m_data, "生活支出")
        m_asset = sum_type(m_data, "貯蓄・投資")
        monthly_rows.append({
            "月": month_key, "収入": m_income["total"],
            "生活支出": m_expense, "投資・貯金": m_asset,
            "残額": m_income["total"] - m_expense - m_asset,
        })
    st.dataframe(pd.DataFrame(monthly_rows), use_container_width=True, hide_index=True,
                 column_config={
                     "収入": st.column_config.NumberColumn(format="¥%d"),
                     "生活支出": st.column_config.NumberColumn(format="¥%d"),
                     "投資・貯金": st.column_config.NumberColumn(format="¥%d"),
                     "残額": st.column_config.NumberColumn(format="¥%d"),
                 })

    # 年間分析画面で期間を変更した場合、設定にも反映できる
    if st.button("この12か月間を計画期間として保存", use_container_width=True):
        save_setting("start_year", start_year)
        save_setting("start_month", start_month)
        st.success(f"計画期間を {period_name} に変更しました。")
        st.rerun()


# =====================================================
# SETTINGS
# =====================================================

elif page == "設定":
    st.markdown('<div class="section-head">家計・資産形成の設定</div>', unsafe_allow_html=True)
    st.caption("毎月の予算、児童手当、ボーナス配分、12か月間の目標を設定します。")
    with st.form("settings_form"):
        st.markdown("### 基本設定")
        take_home = st.number_input("未入力月の初期給与手取り", min_value=0, value=settings["take_home"], step=5000)
        annual_target = st.number_input("12か月間の資産形成目標", min_value=0, value=settings["annual_target"], step=100000)
        start_year = st.number_input("計画開始年", min_value=2020, max_value=2100, value=settings["start_year"], step=1)
        start_month = st.selectbox("計画開始月", list(range(1, 13)), index=settings["start_month"] - 1)
        st.info(f"現在の計画期間：{period_label(int(start_year), int(start_month))}")

        st.markdown("### 毎月の資産形成")
        nisa_monthly = st.number_input("NISA月額", min_value=0, value=settings["nisa_monthly"], step=5000)
        child_monthly = st.number_input("児童手当（月平均・子ども用）", min_value=0, value=settings["child_monthly"], step=5000)
        year_end_refund = st.number_input("年末調整還付金（仮設定）", min_value=0, value=settings["year_end_refund"], step=10000)
        st.info("24万4,460円は前年の還付実績を参考にした仮設定です。2026年分の実額が分かったら更新してください。")

        st.markdown("### ボーナス配分（1回あたり）")
        bonus_savings = st.number_input("現金貯金", min_value=0, value=settings["bonus_savings"], step=10000)
        bonus_tax = st.number_input("固定資産税など", min_value=0, value=settings["bonus_tax"], step=5000)
        bonus_free = st.number_input("自由費", min_value=0, value=settings["bonus_free"], step=10000)
        bonus_horse = st.number_input("競馬予算", min_value=0, value=settings["bonus_horse"], step=5000)
        bonus_count = st.number_input("12か月間のボーナス回数", min_value=0, max_value=4, value=settings["bonus_count"], step=1)

        st.markdown("### 毎月の生活予算")
        horse_monthly = st.number_input("競馬予算", min_value=0, value=settings["horse_monthly"], step=1000)
        water_electricity = st.number_input("水道・電気", min_value=0, value=settings["water_electricity"], step=1000)
        communication = st.number_input("通信費", min_value=0, value=settings["communication"], step=1000)
        insurance = st.number_input("生命保険", min_value=0, value=settings["insurance"], step=1000)
        gasoline = st.number_input("ガソリン", min_value=0, value=settings["gasoline"], step=1000)
        lessons = st.number_input("子どもの習い事", min_value=0, value=settings["lessons"], step=1000)
        subscriptions = st.number_input("サブスク", min_value=0, value=settings["subscriptions"], step=500)
        food_daily = st.number_input("食費・外食・日用品・衣服", min_value=0, value=settings["food_daily"], step=5000)
        saved = st.form_submit_button("設定を保存", use_container_width=True)

    if saved:
        values = {
            "take_home": take_home, "annual_target": annual_target,
            "start_year": start_year, "start_month": start_month,
            "nisa_monthly": nisa_monthly, "child_monthly": child_monthly,
            "year_end_refund": year_end_refund, "bonus_savings": bonus_savings,
            "bonus_tax": bonus_tax, "bonus_free": bonus_free,
            "bonus_horse": bonus_horse, "bonus_count": bonus_count,
            "horse_monthly": horse_monthly, "water_electricity": water_electricity,
            "communication": communication, "insurance": insurance,
            "gasoline": gasoline, "lessons": lessons,
            "subscriptions": subscriptions, "food_daily": food_daily,
        }
        for key, value in values.items():
            save_setting(key, value)
        st.success("設定を保存しました。")
        st.rerun()

    st.divider()
    st.markdown('<div class="section-head">現在の12か月間資産形成プラン（目安）</div>', unsafe_allow_html=True)
    current_settings = get_settings()
    current_plan = calculate_plan(current_settings)
    st.caption(f"計画期間：{period_label(current_settings['start_year'], current_settings['start_month'])}")
    st.write(f"- NISA：12か月で {yen(current_plan['nisa_annual'])}")
    st.write(f"- 児童手当：12か月で {yen(current_plan['child_annual'])}")
    st.write(f"- ボーナス貯金：12か月で {yen(current_plan['bonus_annual'])}")
    st.write(f"- 給料からの現金貯金：12か月で {yen(current_plan['salary_savings_annual'])}（月平均 {yen(current_plan['monthly_salary_savings'])}）")


# =====================================================
# FOOTER
# =====================================================

st.divider()
st.caption(
    "GEO MONEY | データは geo_money.db に保存されます。"
    "既存の収支・月別手取り・ボーナスデータは維持されます。定期的にデータベースをバックアップしてください。"
)
