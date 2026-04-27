import streamlit as st
import pandas as pd
import numpy as np
import google.generativeai as genai
import io

# ==========================================
# 页面与全局配置
# ==========================================
st.set_page_config(
    page_title="智能财务往来对账系统",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义 CSS 样式优化表格显示
st.markdown("""
    <style>
    .dataframe {font-size: 14px;}
    .stButton>button {width: 100%;}
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 侧边栏：配置与数据上传
# ==========================================
with st.sidebar:
    st.header("⚙️ 系统配置")
    api_key = st.text_input("输入 Gemini API Key", type="password", help="用于生成财务审计建议。如不填，仅可使用数据比对功能。")
    
    st.divider()
    st.header("📁 数据上传")
    st.markdown("**1. 需求登记表（客户端）**")
    file_req = st.file_uploader("上传申请记录 (Excel/CSV)", type=["csv", "xlsx", "xls"], key="req")
    
    st.markdown("**2. 实充记录表（公司端）**")
    file_act = st.file_uploader("上传实充记录 (Excel/CSV)", type=["csv", "xlsx", "xls"], key="act")

# ==========================================
# 核心数据处理函数
# ==========================================
def load_data(file):
    if file.name.endswith('.csv'):
        return pd.read_csv(file)
    else:
        return pd.read_excel(file)

def process_reconciliation(df_req, df_act, req_cols, act_cols):
    """执行核心对账逻辑"""
    
    # 重命名列以便统一处理
    df_req = df_req.rename(columns={
        req_cols['id']: 'Account_ID', 
        req_cols['name']: 'Account_Name_Req', 
        req_cols['amount']: 'Amount_Req'
    })
    df_act = df_act.rename(columns={
        act_cols['id']: 'Account_ID', 
        act_cols['name']: 'Account_Name_Act', 
        act_cols['amount']: 'Amount_Act'
    })
    
    # 强制 ID 为字符串格式，防止数值型和字符型匹配失败
    df_req['Account_ID'] = df_req['Account_ID'].astype(str).str.strip()
    df_act['Account_ID'] = df_act['Account_ID'].astype(str).str.strip()
    
    # 强制金额为数值格式
    df_req['Amount_Req'] = pd.to_numeric(df_req['Amount_Req'], errors='coerce').fillna(0)
    df_act['Amount_Act'] = pd.to_numeric(df_act['Amount_Act'], errors='coerce').fillna(0)
    
    # 1. 数据预处理（聚合求和）
    req_grouped = df_req.groupby(['Account_ID']).agg({
        'Amount_Req': 'sum',
        'Account_Name_Req': 'first' # 保留第一个名称用于展示
    }).reset_index()
    
    act_grouped = df_act.groupby(['Account_ID']).agg({
        'Amount_Act': 'sum',
        'Account_Name_Act': 'first'
    }).reset_index()
    
    # 2. 唯一键匹配 (外连接，不遗漏任何 ID)
    merged = pd.merge(req_grouped, act_grouped, on='Account_ID', how='outer')
    
    # 填充缺失值
    merged['Amount_Req'] = merged['Amount_Req'].fillna(0)
    merged['Amount_Act'] = merged['Amount_Act'].fillna(0)
    
    # 3. 计算差异值 (实际充值总额 - 申请充值总额)
    merged['Difference'] = merged['Amount_Act'] - merged['Amount_Req']
    
    # 主体名称合并与校验
    merged['Account_Name'] = merged['Account_Name_Req'].combine_first(merged['Account_Name_Act'])
    merged['Name_Mismatch'] = (merged['Account_Name_Req'].notna() & 
                               merged['Account_Name_Act'].notna() & 
                               (merged['Account_Name_Req'] != merged['Account_Name_Act']))
    
    # 4. 差异识别与分类
    def categorize(row):
        if row['Amount_Req'] > 0 and row['Amount_Act'] == 0:
            return "端口漏充"
        elif row['Amount_Act'] > 0 and row['Amount_Req'] == 0:
            return "客户端漏记/错录"
        elif row['Difference'] != 0:
            return "金额不符"
        else:
            return "匹配一致"
            
    merged['Status'] = merged.apply(categorize, axis=1)
    
    # 添加名称不一致的备注
    merged['Notes'] = np.where(merged['Name_Mismatch'], "注：双方主体名称存在微小差异，已按ID对齐", "")
    
    # 格式化最终输出表
    final_cols = ['Account_ID', 'Account_Name', 'Amount_Req', 'Amount_Act', 'Difference', 'Status', 'Notes']
    result_df = merged[final_cols].rename(columns={
        'Account_ID': '充值帐户 ID',
        'Account_Name': '充值帐户主体',
        'Amount_Req': '申请充值总额',
        'Amount_Act': '实际充值总额',
        'Difference': '差异值 (实充-申请)',
        'Status': '异常类型说明',
        'Notes': '备注'
    })
    
    return result_df

# ==========================================
# 生成 AI 审计建议
# ==========================================
def generate_audit_advice(anomalies_df, api_key):
    genai.configure(api_key=api_key)
    # 使用 Gemini 1.5 Flash 或 2.0 Flash，速度快且逻辑能力强
    model = genai.GenerativeModel('gemini-2.5-flash')
    
    system_prompt = """
    你是一位资深的专业财务往来对账专家，具备极高的数据敏感度和逻辑严密性。
    以下是系统核对出的【异常明细清单】。
    请针对表格中的各类异常情况（金额不符、端口漏充、客户端漏记/错录），给出具体的财务审计及处理建议。
    
    要求：
    1. 结构化输出，按异常类型分类给出建议。
    2. 语言专业、严谨，符合财务合规和审计要求。
    3. 给出具体的业务排查方向（如：检查网关超时、检查销售走单流程、核对账期等）。
    """
    
    # 将异常数据转为 Markdown 表格喂给大模型
    data_str = anomalies_df.to_markdown(index=False)
    prompt = f"{system_prompt}\n\n【异常明细数据】\n{data_str}"
    
    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"AI 生成失败，请检查 API Key 或网络连通性。错误信息: {str(e)}"

# ==========================================
# 主界面 UI
# ==========================================
st.title("📊 智能财务往来自动化对账系统")
st.markdown("基于 `Pandas 数据处理` + `Gemini 智能审计` 的一站式对账解决方案。")

if file_req and file_act:
    # 1. 加载数据
    try:
        df_req = load_data(file_req)
        df_act = load_data(file_act)
    except Exception as e:
        st.error(f"文件读取失败: {e}")
        st.stop()
        
    st.info("💡 请在下方选择两张表中对应的字段，系统将自动进行聚合对账。")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("需求登记表 (客户端) 字段映射")
        req_id = st.selectbox("充值帐户 ID", df_req.columns, index=0, key="req_id")
        req_name = st.selectbox("充值帐户主体名称", df_req.columns, index=1 if len(df_req.columns)>1 else 0, key="req_name")
        req_amount = st.selectbox("申请充值金额", df_req.columns, index=2 if len(df_req.columns)>2 else 0, key="req_amount")
        
    with col2:
        st.subheader("实充记录表 (公司端) 字段映射")
        act_id = st.selectbox("充值帐户 ID", df_act.columns, index=0, key="act_id")
        act_name = st.selectbox("充值帐户主体名称", df_act.columns, index=1 if len(df_act.columns)>1 else 0, key="act_name")
        act_amount = st.selectbox("实际充值金额", df_act.columns, index=2 if len(df_act.columns)>2 else 0, key="act_amount")

    st.divider()
    
    if st.button("🚀 开始执行智能对账", type="primary"):
        with st.spinner("正在进行数据清洗、聚合与比对..."):
            req_cols = {'id': req_id, 'name': req_name, 'amount': req_amount}
            act_cols = {'id': act_id, 'name': act_name, 'amount': act_amount}
            
            # 执行对账
            result_df = process_reconciliation(df_req, df_act, req_cols, act_cols)
            
            # 区分正常与异常数据
            matched_df = result_df[result_df['异常类型说明'] == '匹配一致']
            anomaly_df = result_df[result_df['异常类型说明'] != '匹配一致']
            
            # --- 模块 1: 对账汇总概览 ---
            st.header("1. 对账汇总概览")
            m_col1, m_col2, m_col3 = st.columns(3)
            
            total_req_ids = df_req[req_id].nunique()
            total_req_amount = df_req[req_amount].sum()
            total_act_ids = df_act[act_id].nunique()
            total_act_amount = df_act[act_amount].sum()
            
            m_col1.metric("需求申请端", f"ID数: {total_req_ids}", f"总额: ¥{total_req_amount:,.2f}")
            m_col2.metric("公司执行端", f"ID数: {total_act_ids}", f"总额: ¥{total_act_amount:,.2f}")
            
            # 统计各类状态
            match_count = len(matched_df)
            amt_diff_count = len(anomaly_df[anomaly_df['异常类型说明'] == '金额不符'])
            missing_count = len(anomaly_df[anomaly_df['异常类型说明'].isin(['端口漏充', '客户端漏记/错录'])])
            
            m_col3.metric("核对统计结果", f"一致: {match_count} 项", f"异常: {amt_diff_count} | 漏项: {missing_count}", delta_color="inverse")
            
            # --- 模块 2: 异常明细清单 ---
            st.header("2. 异常明细清单")
            if len(anomaly_df) > 0:
                # 高亮显示异常差异
                st.dataframe(
                    anomaly_df.style.map(
                        lambda x: 'color: red; font-weight: bold;' if x != 0 else '', 
                        subset=['差异值 (实充-申请)']
                    ),
                    use_container_width=True,
                    height=400
                )
                
                # 提供 Excel 下载
                output = io.BytesIO()
                with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
                    anomaly_df.to_excel(writer, index=False, sheet_name='异常明细')
                    matched_df.to_excel(writer, index=False, sheet_name='匹配一致明细')
                st.download_button(
                    label="📥 导出完整对账报告 (Excel)",
                    data=output.getvalue(),
                    file_name="财务对账报告_输出.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )
                
                # --- 模块 3: 财务审计建议 (AI) ---
                st.header("3. 智能财务审计建议")
                if api_key:
                    with st.spinner("Gemini 正在分析异常数据并生成审计建议..."):
                        # 为了避免 token 超限，最多选取前 50 条异常进行模式分析
                        sample_anomalies = anomaly_df.head(50) 
                        advice = generate_audit_advice(sample_anomalies, api_key)
                        st.markdown(f"> **Gemini 专家建议：**\n\n{advice}")
                else:
                    st.warning("⚠️ 未配置 Gemini API Key，请在左侧边栏配置后以解锁 AI 审计建议功能。")
                    
            else:
                st.success("🎉 太棒了！所有账目完全匹配，未发现任何异常差异。")
                st.balloons()
else:
    st.info("👈 请在左侧边栏上传【需求登记表】和【实充记录表】开始对账。")
    
    # 提供示例说明
    st.markdown("### 系统运行逻辑概览：")
    st.markdown("""
    1. **精准去重汇总：** 自动根据 `充值帐户 ID` 将同一客户的多笔小额充值/申请进行合并汇总。
    2. **自动容错比对：** 以 ID 为绝对主键，智能识别主体名称微小变化并备注，计算公式强制锁定：`差异值 = 实充总额 - 申请总额`。
    3. **AI 智能审计：** 识别出【金额不符】、【端口漏充】、【客户端漏记】后，接入 Gemini 生成专业排查指导。
    """)

