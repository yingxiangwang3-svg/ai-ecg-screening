import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# 1. 页面基本配置
st.set_page_config(page_title="AI-ECG 心衰前置筛查系统", layout="wide", initial_sidebar_state="expanded")

# 设置全局绘图字体支持中文（防止热力图标签乱码）
plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows系统常用黑体，Mac用户可改为 'Arial Unicode MS'
plt.rcParams['axes.unicode_minus'] = False

# 2. 模拟数据生成器（模拟绍兴验证集中的典型病例）
def get_mock_patient_data(patient_id):
    if patient_id == "病例 SX-001 (正常窦性心律)":
        return {
            "id": "SX-001", "age": 68, "gender": "男", "history": "高血压病史 5 年",
            "prediction": "正常", "confidence": 0.92, "label": 0, "type": "normal"
        }
    elif patient_id == "病例 SX-045 (高危心衰/左束支传导阻滞)":
        return {
            "id": "SX-045", "age": 72, "gender": "女", "history": "冠心病史 8 年，近期伴有轻度呼吸困难",
            "prediction": "高危心衰", "confidence": 0.88, "label": 1, "type": "hf"
        }
    else:
        return {
            "id": "SX-112", "age": 55, "gender": "男", "history": "糖尿病史 3 年，体检门诊机会性筛查",
            "prediction": "正常", "confidence": 0.78, "label": 0, "type": "noise"
        }

# 3. 网页主标题与导言
st.title("🫀 面向基层医疗机构的心力衰竭 AI-ECG 前置筛查系统")
st.markdown("---")

# 4. 侧边栏控制面板
st.sidebar.header("📂 数据输入与控制中心")
data_source = st.sidebar.radio("选择数据读取方式", ["使用模拟验证集病例", "上传本地 XML 心电波形"])

selected_patient = None
if data_source == "使用模拟验证集病例":
    patient_choice = st.sidebar.selectbox(
        "请选择绍兴验证集样本进行测试：",
        ["病例 SX-001 (正常窦性心律)", "病例 SX-045 (高危心衰/左束支传导阻滞)", "病例 SX-112 (正常伴轻微基线漂移)"]
    )
    selected_patient = get_mock_patient_data(patient_choice)
else:
    uploaded_file = st.sidebar.file_uploader("上传患者心电 XML 文件 (.xml, .hea)", type=["xml", "hea"])
    if uploaded_file is not None:
        st.sidebar.success("文件上传成功！")
        # 实际运行中这里会解析XML，这里先默认使用SX-045作为演示
        selected_patient = get_mock_patient_data("病例 SX-045 (高危心衰/左束支传导阻滞)")

run_analysis = st.sidebar.button("🚀 运行 1D-ResNet 算法分析", type="primary")

# 5. 主页面布局
if selected_patient:
    # 模块一：患者临床基线资料展示
    st.subheader("📋 患者临床基线资料 (Demographics)")
    col1, col2, col3, col4 = st.columns(4)
    with col1: st.metric("患者编号", selected_patient["id"])
    with col2: st.metric("年龄", f"{selected_patient['age']} 岁")
    with col3: st.metric("性别", selected_patient["gender"])
    with col4: st.metric("既往史/主诉", selected_patient["history"])

    st.markdown("---")

    # 模块二：AI 诊断结果看板（点击运行按钮后触发）
    if run_analysis:
        st.subheader("🔮 1D-ResNet 深度学习决策输出")
        
        # 根据预测结果动态渲染样式
        pred_res = selected_patient["prediction"]
        conf_val = selected_patient["confidence"]
        
        col_res, col_prob = st.columns([1, 2])
        
        with col_res:
            if pred_res == "高危心衰":
                st.error(f"🚨 筛查预警：{pred_res}")
                st.markdown("**临床建议：** 该患者电生理特征提示极高心源性风险，建议立即转诊至上级医院进行**超声心动图(Echo)**或**利钠肽(BNP)**检测确诊。")
            else:
                st.success(f"✅ 筛查结果：{pred_res}")
                st.markdown("**临床建议：** 当前电生理未见明显心衰再重构指纹，建议在基层卫生院继续随访。")
                
        with col_prob:
            st.markdown(f"**模型置信度 (Confidence Probability): {conf_val*100:.1f}%**")
            st.progress(int(conf_val * 100))
            
        st.markdown("---")
        
        # 模块三：Grad-CAM 可解释性热力图可视化
        st.subheader("📊 决策可视化解构 (Grad-CAM 可解释性分析)")
        st.markdown("下方热力图展示了 1D-ResNet 模型对标准 12 导联中 V1 导联信号的注意力分布。**红色高亮区域**代表模型判定该患者是否属于心衰高危的核心病理学依据。")
        
        # 用 numpy 模拟一段 10 秒 500Hz 的心电图波形 (PQRST波群)
        fs = 500
        t = np.linspace(0, 10, 5000)
        # 简单的正弦模拟心跳率
        heart_rate_base = np.sin(2 * np.pi * 1.2 * t) 
        
        # 重新平滑信号
        np.random.seed(42)
        ecg_signal = np.sin(2 * np.pi * 1.1 * t) * 0.3 # 基础慢波
        for p in range(1, 10):
            center = int(p * 520)
            if center < 5000:
                # 模拟R波
                ecg_signal[center-15:center+15] += 2.5 * (1 - np.abs(np.linspace(-1, 1, 30)))
                # 模拟T波
                ecg_signal[center+40:center+120] += 0.4 * np.sin(np.linspace(0, np.pi, 80))
        
        if selected_patient["type"] == "hf":
            # 宽大畸形的QRS特殊形态
            for p in range(1, 10):
                center = int(p * 520)
                if center < 5000:
                    ecg_signal[center-30:center+30] += 0.8 * np.sin(np.linspace(-np.pi, np.pi, 60))
        
        # 模拟 Grad-CAM 权重值
        cam_weight = np.zeros_like(t)
        if selected_patient["type"] == "hf":
            # 如果是心衰，让模型高度关注异常变异的QRS和ST段
            for p in range(1, 10):
                center = int(p * 520)
                if center < 5000:
                    cam_weight[center-40:center+80] = np.random.uniform(0.7, 1.0, 120)
        else:
            # 正常人的权重分布较均匀或集中在常规P波
            for p in range(1, 10):
                center = int(p * 520)
                if center < 5000:
                    cam_weight[center-10:center+10] = np.random.uniform(0.1, 0.4, 20)
                    
        # 使用 matplotlib 绘制带有渐变背景色的热力图
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(t[:1500], ecg_signal[:1500], color='black', label='ECG 原始信号 (Lead V1)', linewidth=1.5)
        
        # 用不同的颜色填充权重区域实现热力图效果
        for i in range(0, 1499, 5):
            weight = cam_weight[i]
            if weight > 0.5:
                ax.axvspan(t[i], t[i+5], color='red', alpha=float(weight * 0.4), lw=0)
            elif weight > 0.2:
                ax.axvspan(t[i], t[i+5], color='yellow', alpha=float(weight * 0.3), lw=0)
            else:
                ax.axvspan(t[i], t[i+5], color='blue', alpha=0.05, lw=0)
                
        ax.set_title(f"心力衰竭决策演级 Grad-CAM 映射 (患者编号: {selected_patient['id']})", fontsize=14)
        ax.set_xlabel("时间步长 (Time Steps / Seconds)", fontsize=10)
        ax.set_ylabel("标准化波幅 (Normalized Amplitude)", fontsize=10)
        ax.legend(loc="upper right")
        ax.grid(True, linestyle='--', alpha=0.5)
        
        # 将 matplotlib 图表渲染到 Streamlit 网页
        st.pyplot(fig)
        
    else:
        st.info("💡 提示：请点击左侧控制面板中的「运行 1D-ResNet 算法分析」按钮，查看 AI 决策看板及可解释性分析。")