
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

html, body, [class*="css"] {
    font-family: Inter, sans-serif;
}

.stApp {
    background: radial-gradient(
        circle at 15% 0%,
        #172b45 0%,
        #0b1220 42%,
        #080d17 100%
    );
    color: #edf4ff;
}

[data-testid="stSidebar"] {
    background: #0b1422;
    border-right: 1px solid #23344b;
}

[data-testid="stHeader"] {
    background: rgba(8,13,23,0.85);
}

.geo-kicker {
    color: #8da8c7;
    font-size: .78rem;
    letter-spacing: .18em;
    font-weight: 700;
}

.geo-title {
    color: #f2f7ff;
    font-size: 2.1rem;
    font-weight: 800;
    letter-spacing: .06em;
    margin: 0;
}

.geo-sub {
    color: #9bb0c9;
    margin-top: .15rem;
}

.metric-card {
    background: linear-gradient(
        145deg,
        rgba(25,43,66,.96),
        rgba(13,24,39,.96)
    );
    border: 1px solid #2b405a;
    border-radius: 16px;
    padding: 18px 20px;
    min-height: 112px;
}

.metric-label {
    color: #9eb3cd;
    font-size: .82rem;
    margin-bottom: 8px;
}

.metric-value {
    color: #f4f8ff;
    font-size: 1.75rem;
    font-weight: 800;
    line-height: 1.2;
}

.metric-note {
    color: #8fa6c1;
    font-size: .75rem;
    margin-top: 7px;
}

.section-head {
    color: #eaf2ff;
    font-size: 1.1rem;
    font-weight: 700;
    margin: .4rem 0 .7rem;
}

div[data-testid="stForm"] {
    background: rgba(18,31,49,.75);
    border: 1px solid #2b405a;
    padding: 16px;
    border-radius: 14px;
}

.stButton button,
.stFormSubmitButton button {
    border-radius: 10px;
    font-weight: 700;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# DATABASE
# =====================================================

def connect():
    con = sqlite3.connect(
        DB_PATH,
        check_same_thread=False
    )

    # 既存の収支テーブルを維持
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

    # 設定テーブル
    con.execute("""
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
    """)

    # 月別手取りテーブル
    con.execute("""
        CREATE TABLE IF NOT EXISTS monthly_income (
            month TEXT PRIMARY KEY,
            amount INTEGER NOT NULL
        )
    """)

    defaults = {
        "take_home": 270000,
        "annual_target": 2000000,
        "start_year": 2026,
        "start_month": 12,
        "nisa_monthly": 60000,
        "child_monthly": 50000,
        "bonus_savings": 200000,
        "bonus_count": 2,
        "year_end_refund": 244460,
        "horse_monthly": 15000,
        "water_electricity": 25000,
        "communication": 13000,
        "insurance": 5000,
        "gasoline": 15000,
        "lessons": 10000,
        "subscriptions": 2000,
        "food_daily": 95000,
    }

    for key, value in defaults.items():
        con.execute("""
            INSERT OR IGNORE INTO settings (key, value)
            VALUES (?, ?)
        """, (key, str(value)))

    con.commit()
    return con


conn = connect()


# =====================================================
# COMMON FUNCTIONS
# =====================================================

def yen(value):
    return f"¥{int(value):,}"


def get_settings():
    rows = conn.execute(
        "SELECT key, value FROM settings"
    ).fetchall()

    return {
        key: int(value)
        for key, value in rows
    }


def save_setting(key, value):
    conn.execute("""
        INSERT INTO settings (key, value)
        VALUES (?, ?)
        ON CONFLICT(key)
        DO UPDATE SET value = excluded.value
    """, (key, str(int(value))))

    conn.commit()


def get_monthly_income(month):
    row = conn.execute("""
        SELECT amount
        FROM monthly_income
        WHERE month = ?
    """, (month,)).fetchone()

    if row:
        return int(row[0])

    return settings["take_home"]


def save_monthly_income(month, amount):
    conn.execute("""
        INSERT INTO monthly_income (month, amount)
        VALUES (?, ?)
        ON CONFLICT(month)
        DO UPDATE SET amount = excluded.amount
    """, (month, int(amount)))

    conn.commit()


def get_yearly_average_income(year):
    rows = conn.execute("""
        SELECT amount
        FROM monthly_income
        WHERE month LIKE ?
        ORDER BY month
    """, (f"{year}-%",)).fetchall()

    if not rows:
        return None

    values = [int(row[0]) for row in rows]

    return {
        "average": round(sum(values) / len(values)),
        "count": len(values),
        "total": sum(values),
    }


def load_transactions():
    return pd.read_sql_query("""
        SELECT
            id,
            tx_date,
            tx_type,
            category,
            amount,
            memo
        FROM transactions
        ORDER BY tx_date DESC, id DESC
    """, conn)


def add_transaction(
    tx_date,
    tx_type,
    category,
    amount,
    memo
):
    conn.execute("""
        INSERT INTO transactions (
            tx_date,
            tx_type,
            category,
            amount,
            memo
        )
        VALUES (?, ?, ?, ?, ?)
    """, (
        tx_date.isoformat(),
        tx_type,
        category,
        int(amount),
        memo.strip()
    ))

    conn.commit()


def delete_transaction(tx_id):
    conn.execute("""
        DELETE FROM transactions
        WHERE id = ?
    """, (int(tx_id),))

    conn.commit()


# =====================================================
# SETTINGS
# =====================================================

settings = get_settings()


# =====================================================
# ASSET FORMATION CALCULATION
# =====================================================

def calculate_plan(s):

    nisa_annual = s["nisa_monthly"] * 12

    child_annual = (
        s["child_monthly"] * 12
    )

    bonus_annual = (
        s["bonus_savings"] *
        s["bonus_count"]
    )

    required_from_salary_and_refund = max(
        0,
        s["annual_target"]
        - nisa_annual
        - child_annual
        - bonus_annual
    )

    salary_savings_annual = max(
        0,
        required_from_salary_and_refund
        - s["year_end_refund"]
    )

    monthly_salary_savings = math.ceil(
        salary_savings_annual / 12
    )

    refund_surplus = max(
        0,
        s["year_end_refund"]
        - required_from_salary_and_refund
    )

    return {
        "nisa_annual": nisa_annual,
        "child_annual": child_annual,
        "bonus_annual": bonus_annual,
        "salary_savings_annual": salary_savings_annual,
        "monthly_salary_savings": monthly_salary_savings,
        "refund_surplus": refund_surplus,
        "required_from_salary_and_refund":
            required_from_salary_and_refund,
    }


plan = calculate_plan(settings)


# =====================================================
# MONTHLY BUDGET
# =====================================================

def get_monthly_budget(s, plan):

    return {
        "NISA積立": s["nisa_monthly"],
        "現金貯金（給料から）":
            plan["monthly_salary_savings"],
        "水道・電気": s["water_electricity"],
        "通信費": s["communication"],
        "生命保険": s["insurance"],
        "ガソリン": s["gasoline"],
        "子どもの習い事": s["lessons"],
        "サブスク": s["subscriptions"],
        "食費・外食・日用品・衣服":
            s["food_daily"],
        "競馬": s["horse_monthly"],
    }


MONTHLY_PLAN = get_monthly_budget(
    settings,
    plan
)

CATEGORIES = list(MONTHLY_PLAN.keys()) + [
    "医療・薬",
    "教育・学校",
    "車・交通",
    "家具・家電",
    "交際・レジャー",
    "その他",
]

ASSET_CATEGORIES = [
    "NISA積立",
    "現金貯金（給料から）",
    "子ども用資金（児童手当）",
    "ボーナス貯金",
]

TYPE_OPTIONS = [
    "生活支出",
    "貯蓄・投資",
    "臨時収入",
]


# =====================================================
# SIDEBAR
# =====================================================

today = date.today()

default_month = today.strftime("%Y-%m")

with st.sidebar:

    st.markdown(
        '<div class="geo-kicker">'
        'PERSONAL FINANCE SYSTEM'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="geo-title" '
        'style="font-size:1.5rem">'
        'GEO MONEY</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "家計を見える化して、資産形成を続ける。"
    )

    page = st.radio(
        "MENU",
        [
            "ダッシュボード",
            "収支を入力",
            "明細・修正",
            "年間プラン",
            "設定",
        ]
    )

    st.divider()

    selected_month = st.text_input(
        "表示する月（YYYY-MM）",
        value=default_month
    )

    valid_month = False

    try:
        date(
            int(selected_month[:4]),
            int(selected_month[5:7]),
            1
        )

        valid_month = (
            len(selected_month) == 7
            and selected_month[4] == "-"
        )

    except (ValueError, TypeError):
        valid_month = False

    if not valid_month:
        st.warning(
            "月は YYYY-MM 形式で入力してください。"
        )

        selected_month = default_month


# =====================================================
# DATA
# =====================================================

df = load_transactions()

if not df.empty:
    month_df = df[
        df["tx_date"].str.startswith(
            selected_month
        )
    ].copy()
else:
    month_df = df.copy()


current_income = get_monthly_income(
    selected_month
)

year_average = get_yearly_average_income(
    selected_month[:4]
)


# =====================================================
# HEADER
# =====================================================

st.markdown(
    '<div class="geo-kicker">'
    'GEO FINANCIAL CONTROL'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="geo-title">GEO MONEY</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="geo-sub">'
    '毎月の収支と、家族の未来のための資産形成を管理。'
    '</div>',
    unsafe_allow_html=True
)

st.write("")


# =====================================================
# DASHBOARD
# =====================================================

if page == "ダッシュボード":

    st.markdown(
        '<div class="section-head">'
        '月別手取り管理'
        '</div>',
        unsafe_allow_html=True
    )

    st.caption(
        f"現在表示中：{selected_month}"
    )

    with st.form("monthly_income_form"):

        monthly_income = st.number_input(
            "この月の手取り（円）",
            min_value=0,
            max_value=10000000,
            value=int(current_income),
            step=1000
        )

        income_saved = st.form_submit_button(
            "手取りを保存",
            use_container_width=True
        )

        if income_saved:

            save_monthly_income(
                selected_month,
                monthly_income
            )

            st.success(
                "この月の手取りを保存しました。"
            )

            st.rerun()

    current_income = get_monthly_income(
        selected_month
    )

    if year_average:

        st.caption(
            f"{selected_month[:4]}年の入力済み平均手取り："
            f"{yen(year_average['average'])}"
            f"（{year_average['count']}か月分）"
        )

    st.divider()

    living = (
        int(
            month_df.loc[
                month_df.tx_type == "生活支出",
                "amount"
            ].sum()
        )
        if not month_df.empty else 0
    )

    saving = (
        int(
            month_df.loc[
                month_df.tx_type == "貯蓄・投資",
                "amount"
            ].sum()
        )
        if not month_df.empty else 0
    )

    budgeted = sum(MONTHLY_PLAN.values())

    remaining = (
        current_income - budgeted
    )

    c1, c2, c3, c4 = st.columns(4)

    cards = [
        (
            "手取り月収",
            yen(current_income),
            "住宅ローン・車保険控除後"
        ),
        (
            "登録した生活支出",
            yen(living),
            "入力した実績"
        ),
        (
            "登録した貯蓄・投資",
            yen(saving),
            "NISA・現金貯金など"
        ),
        (
            "予算上の予備費",
            yen(remaining),
            "月次計画ベース"
        ),
    ]

    for col, (label, value, note) in zip(
        [c1, c2, c3, c4],
        cards
    ):

        with col:

            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-label">{label}</div>'
                f'<div class="metric-value">{value}</div>'
                f'<div class="metric-note">{note}</div>'
                f'</div>',
                unsafe_allow_html=True
            )

    st.write("")

    left, right = st.columns([1.2, 1])

    with left:

        st.markdown(
            '<div class="section-head">'
            '今月の予算と実績'
            '</div>',
            unsafe_allow_html=True
        )

        rows = []

        for category, budget in MONTHLY_PLAN.items():

            actual = (
                int(
                    month_df.loc[
                        month_df.category == category,
                        "amount"
                    ].sum()
                )
                if not month_df.empty else 0
            )

            rows.append({
                "項目": category,
                "予算": budget,
                "実績": actual,
                "残り": budget - actual,
            })

        budget_df = pd.DataFrame(rows)

        st.dataframe(
            budget_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "予算":
                    st.column_config.NumberColumn(
                        format="¥%d"
                    ),
                "実績":
                    st.column_config.NumberColumn(
                        format="¥%d"
                    ),
                "残り":
                    st.column_config.NumberColumn(
                        format="¥%d"
                    ),
            },
        )

    with right:

        st.markdown(
            '<div class="section-head">'
            '今月の支出内訳'
            '</div>',
            unsafe_allow_html=True
        )

        expense_df = (
            month_df[
                month_df.tx_type == "生活支出"
            ]
            if not month_df.empty
            else pd.DataFrame()
        )

        if not expense_df.empty:

            chart = (
                expense_df.groupby(
                    "category",
                    as_index=False
                )["amount"]
                .sum()
                .sort_values(
                    "amount",
                    ascending=False
                )
            )

            st.bar_chart(
                chart.set_index("category")
            )

        else:

            st.info(
                "まだ実績がありません。"
            )

        st.markdown(
            '<div class="section-head">'
            '資産形成の基本ルール'
            '</div>',
            unsafe_allow_html=True
        )

        st.markdown(f"""
        - **NISA：月 {yen(settings['nisa_monthly'])}**
        - 給料からの現金貯金：月 {yen(plan['monthly_salary_savings'])}
        - 児童手当：月 {yen(settings['child_monthly'])}（子ども用）
        - ボーナス貯金：年間 {yen(plan['bonus_annual'])}
        - 競馬予算：月 {yen(settings['horse_monthly'])}
        """)

    st.divider()

    st.markdown(
        '<div class="section-head">'
        '年間資産形成の進捗目標'
        '</div>',
        unsafe_allow_html=True
    )

    st.metric(
        "年間目標",
        yen(settings["annual_target"])
    )

    st.caption(
        f"NISA {yen(plan['nisa_annual'])} ＋ "
        f"児童手当 {yen(plan['child_annual'])} ＋ "
        f"ボーナス {yen(plan['bonus_annual'])} ＋ "
        "給料・還付金からの貯金"
    )


# =====================================================
# TRANSACTION ENTRY
# =====================================================

elif page == "収支を入力":

    st.markdown(
        '<div class="section-head">'
        '新しい明細を登録'
        '</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "日々の支出、貯蓄・投資、臨時収入を記録できます。"
    )

    with st.form(
        "add_transaction_form",
        clear_on_submit=True
    ):

        col1, col2 = st.columns(2)

        tx_date = col1.date_input(
            "日付",
            value=today
        )

        tx_type = col2.selectbox(
            "種類",
            TYPE_OPTIONS
        )

        if tx_type == "生活支出":

            category_options = CATEGORIES

        elif tx_type == "貯蓄・投資":

            category_options = ASSET_CATEGORIES

        else:

            category_options = [
                "給与",
                "児童手当",
                "ボーナス",
                "年末調整還付金",
                "その他収入",
            ]

        category = st.selectbox(
            "項目",
            category_options
        )

        amount = st.number_input(
            "金額（円）",
            min_value=1,
            max_value=10000000,
            value=1000,
            step=500
        )

        memo = st.text_input(
            "メモ（任意）",
            placeholder="例：スーパー、電気代、NISA積立など"
        )

        submitted = st.form_submit_button(
            "この内容で登録",
            use_container_width=True
        )

        if submitted:

            add_transaction(
                tx_date,
                tx_type,
                category,
                amount,
                memo
            )

            st.success(
                f"{yen(amount)} を登録しました。"
            )

            st.rerun()


# =====================================================
# TRANSACTION LIST
# =====================================================

elif page == "明細・修正":

    st.markdown(
        '<div class="section-head">'
        '登録済み明細'
        '</div>',
        unsafe_allow_html=True
    )

    if df.empty:

        st.info(
            "まだ明細がありません。"
        )

    else:

        st.dataframe(
            df.drop(columns=["id"]),
            use_container_width=True,
            hide_index=True,
            column_config={
                "amount":
                    st.column_config.NumberColumn(
                        "金額",
                        format="¥%d"
                    )
            },
        )

        st.markdown(
            '<div class="section-head">'
            '明細を削除'
            '</div>',
            unsafe_allow_html=True
        )

        options = {
            (
                f"{row.tx_date}｜"
                f"{row.tx_type}｜"
                f"{row.category}｜"
                f"{yen(row.amount)}｜"
                f"{row.memo}"
            ): int(row.id)
            for row in df.itertuples()
        }

        selected_label = st.selectbox(
            "削除する明細",
            list(options.keys())
        )

        if st.button(
            "選択した明細を削除",
            type="secondary"
        ):

            delete_transaction(
                options[selected_label]
            )

            st.success(
                "明細を削除しました。"
            )

            st.rerun()


# =====================================================
# ANNUAL PLAN
# =====================================================

elif page == "年間プラン":

    st.markdown(
        '<div class="section-head">'
        '年間資産形成プラン'
        '</div>',
        unsafe_allow_html=True
    )

    plan = calculate_plan(settings)

    table = pd.DataFrame([
        [
            "NISA積立",
            settings["nisa_monthly"],
            plan["nisa_annual"],
            "長期投資"
        ],
        [
            "給料からの現金貯金",
            plan["monthly_salary_savings"],
            plan["salary_savings_annual"],
            "還付金を考慮して自動計算"
        ],
        [
            "児童手当",
            settings["child_monthly"],
            plan["child_annual"],
            "子ども用口座で管理"
        ],
        [
            "ボーナス貯金",
            0,
            plan["bonus_annual"],
            "1回あたりの貯金額 × 回数"
        ],
        [
            "年末調整還付金",
            0,
            settings["year_end_refund"],
            "前年参考値。実額に更新"
        ],
    ], columns=[
        "項目",
        "月額目安",
        "年間目標",
        "メモ"
    ])

    st.dataframe(
        table,
        use_container_width=True,
        hide_index=True,
        column_config={
            "月額目安":
                st.column_config.NumberColumn(
                    format="¥%d"
                ),
            "年間目標":
                st.column_config.NumberColumn(
                    format="¥%d"
                ),
        },
    )

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">
                年間資産形成目標
            </div>
            <div class="metric-value">
                {yen(settings['annual_target'])}
            </div>
            <div class="metric-note">
                NISA・現金貯金・児童手当を含む。運用益は含まない。
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    st.markdown(
        '<div class="section-head">'
        '給料から必要な現金貯金'
        '</div>',
        unsafe_allow_html=True
    )

    st.metric(
        "毎月の必要貯金額",
        yen(plan["monthly_salary_savings"])
    )

    st.caption(
        f"年間目標のうち、NISA・児童手当・ボーナスで "
        f"{yen(plan['nisa_annual'] + plan['child_annual'] + plan['bonus_annual'])} を確保。"
    )

    st.caption(
        f"残りの必要額 "
        f"{yen(plan['required_from_salary_and_refund'])} から "
        f"年末調整還付金 "
        f"{yen(settings['year_end_refund'])} を差し引いて計算。"
    )

    if plan["refund_surplus"] > 0:

        st.success(
            f"還付金に余裕があります："
            f"{yen(plan['refund_surplus'])}"
        )

    st.divider()

    st.markdown(
        '<div class="section-head">'
        '月別手取りの年間実績'
        '</div>',
        unsafe_allow_html=True
    )

    year = st.number_input(
        "確認する年",
        min_value=2020,
        max_value=2100,
        value=settings["start_year"],
        step=1
    )

    income_rows = conn.execute("""
        SELECT month, amount
        FROM monthly_income
        WHERE month LIKE ?
        ORDER BY month
    """, (f"{year}-%",)).fetchall()

    if income_rows:

        income_df = pd.DataFrame(
            income_rows,
            columns=["月", "手取り"]
        )

        income_df["手取り"] = income_df[
            "手取り"
        ].astype(int)

        st.dataframe(
            income_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "手取り":
                    st.column_config.NumberColumn(
                        format="¥%d"
                    )
            }
        )

        avg = round(
            income_df["手取り"].mean()
        )

        total = int(
            income_df["手取り"].sum()
        )

        c1, c2 = st.columns(2)

        c1.metric(
            "入力済み平均手取り",
            yen(avg)
        )

        c2.metric(
            "入力済み手取り合計",
            yen(total)
        )

        st.caption(
            f"{len(income_df)}か月分の入力実績です。"
        )

    else:

        st.info(
            "この年の手取り実績はまだありません。"
        )

    st.divider()

    st.markdown(
        '<div class="section-head">'
        'ボーナスの配分ルール（1回あたり）'
        '</div>',
        unsafe_allow_html=True
    )

    bonus = pd.DataFrame([
        [
            "現金貯金",
            settings["bonus_savings"]
        ],
        [
            "自由費",
            100000
        ],
        [
            "競馬予算",
            20000
        ],
        [
            "固定資産税",
            30000
        ],
    ], columns=[
        "項目",
        "金額"
    ])

    st.dataframe(
        bonus,
        use_container_width=True,
        hide_index=True,
        column_config={
            "金額":
                st.column_config.NumberColumn(
                    format="¥%d"
                )
        }
    )

    st.caption(
        "ボーナスの手取り35万円を想定した配分です。"
    )


# =====================================================
# SETTINGS
# =====================================================

elif page == "設定":

    st.markdown(
        '<div class="section-head">'
        '家計・資産形成の設定'
        '</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "変更した内容は保存され、予算と年間計画に反映されます。"
    )

    with st.form("settings_form"):

        st.markdown("### 基本設定")

        take_home = st.number_input(
            "未入力月の初期手取り",
            min_value=0,
            value=settings["take_home"],
            step=5000
        )

        annual_target = st.number_input(
            "年間資産形成目標",
            min_value=0,
            value=settings["annual_target"],
            step=100000
        )

        start_year = st.number_input(
            "計画開始年",
            min_value=2020,
            max_value=2100,
            value=settings["start_year"],
            step=1
        )

        start_month = st.selectbox(
            "計画開始月",
            list(range(1, 13)),
            index=settings["start_month"] - 1
        )

        st.markdown("### 資産形成")

        nisa_monthly = st.number_input(
            "NISA月額",
            min_value=0,
            value=settings["nisa_monthly"],
            step=5000
        )

        child_monthly = st.number_input(
            "児童手当（月額）",
            min_value=0,
            value=settings["child_monthly"],
            step=5000
        )

        bonus_savings = st.number_input(
            "ボーナス1回あたりの貯金",
            min_value=0,
            value=settings["bonus_savings"],
            step=10000
        )

        bonus_count = st.number_input(
            "年間ボーナス回数",
            min_value=0,
            max_value=4,
            value=settings["bonus_count"],
            step=1
        )

        year_end_refund = st.number_input(
            "年末調整還付金（仮設定）",
            min_value=0,
            value=settings["year_end_refund"],
            step=10000
        )

        st.info(
            "24万4,460円は前年実績を参考にした仮設定です。"
            "2026年分の実際の還付金が分かったら更新してください。"
        )

        st.markdown("### 毎月の家計予算")

        horse_monthly = st.number_input(
            "競馬予算",
            min_value=0,
            value=settings["horse_monthly"],
            step=1000
        )

        water_electricity = st.number_input(
            "水道・電気",
            min_value=0,
            value=settings["water_electricity"],
            step=1000
        )

        communication = st.number_input(
            "通信費",
            min_value=0,
            value=settings["communication"],
            step=1000
        )

        insurance = st.number_input(
            "生命保険",
            min_value=0,
            value=settings["insurance"],
            step=1000
        )

        gasoline = st.number_input(
            "ガソリン",
            min_value=0,
            value=settings["gasoline"],
            step=1000
        )

        lessons = st.number_input(
            "子どもの習い事",
            min_value=0,
            value=settings["lessons"],
            step=1000
        )

        subscriptions = st.number_input(
            "サブスク",
            min_value=0,
            value=settings["subscriptions"],
            step=500
        )

        food_daily = st.number_input(
            "食費・外食・日用品・衣服",
            min_value=0,
            value=settings["food_daily"],
            step=5000
        )

        saved = st.form_submit_button(
            "設定を保存",
            use_container_width=True
        )

        if saved:

            new_values = {
                "take_home": take_home,
                "annual_target": annual_target,
                "start_year": start_year,
                "start_month": start_month,
                "nisa_monthly": nisa_monthly,
                "child_monthly": child_monthly,
                "bonus_savings": bonus_savings,
                "bonus_count": bonus_count,
                "year_end_refund": year_end_refund,
                "horse_monthly": horse_monthly,
                "water_electricity": water_electricity,
                "communication": communication,
                "insurance": insurance,
                "gasoline": gasoline,
                "lessons": lessons,
                "subscriptions": subscriptions,
                "food_daily": food_daily,
            }

            for key, value in new_values.items():

                save_setting(
                    key,
                    value
                )

            st.success(
                "設定を保存しました。"
            )

            st.rerun()


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "GEO MONEY | データは geo_money.db に保存されます。"
    "定期的にデータベースのバックアップを取ってください。"
)
