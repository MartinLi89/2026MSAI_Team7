"""
DSCI 6000 作业1 - A/B测试统计分析
Team5-7: 宋宇、李苏阳、林晓辰、王松、徐思强
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # 使用非GUI后端
import matplotlib.pyplot as plt
from matplotlib import font_manager
import seaborn as sns
from pathlib import Path
from datetime import datetime
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest, proportion_confint
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize
import warnings
warnings.filterwarnings('ignore')

# 设置输出目录和本次运行时间戳
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "workout"
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 设置图表风格和中文字体
sns.set_style("whitegrid")
font_path = SCRIPT_DIR / "fonts" / "NotoSansCJKsc-Regular.otf"
if font_path.exists():
    font_manager.fontManager.addfont(str(font_path))
    chinese_font = font_manager.FontProperties(fname=str(font_path)).get_name()
    plt.rcParams['font.sans-serif'] = [chinese_font]
else:
    plt.rcParams['font.sans-serif'] = [
        'Noto Sans CJK SC', 'Noto Sans CJK JP',
        'Microsoft YaHei', 'SimHei', 'PingFang SC',
        'Arial Unicode MS', 'DejaVu Sans'
    ]
plt.rcParams['axes.unicode_minus'] = False

# ==================== 数据准备 ====================
print("="*60)
print("DSCI 6000 作业1 - A/B测试统计分析")
print("Team5-7: 宋宇、李苏洋、林晓辰、王松、徐思强")
print(f"本次运行时间戳: {RUN_TIMESTAMP}")
print(f"输出目录: {OUTPUT_DIR}")
print("="*60)

# A/B测试数据
control_visitors = 1200  # A组访客数
control_conversions = 72  # A组购买数
treatment_visitors = 1180  # B组访客数
treatment_conversions = 95  # B组购买数

# 计算转化率
control_cr = control_conversions / control_visitors
treatment_cr = treatment_conversions / treatment_visitors
lift = (treatment_cr - control_cr) / control_cr * 100

print("\n【第1部分：原始转化率】")
print(f"对照组(A)转化率: {control_cr:.4f} ({control_cr*100:.2f}%)")
print(f"实验组(B)转化率: {treatment_cr:.4f} ({treatment_cr*100:.2f}%)")
print(f"相对提升: {lift:.2f}%")
print(f"绝对提升: {(treatment_cr - control_cr)*100:.2f}个百分点")

# ==================== 双比例Z检验 ====================
print("\n【第2部分：双比例Z检验（单侧检验）】")
count = np.array([treatment_conversions, control_conversions])
nobs = np.array([treatment_visitors, control_visitors])

# 单侧检验（B > A）
z_stat, p_value_one_sided = proportions_ztest(count, nobs, alternative='larger')
print(f"Z统计量: {z_stat:.4f}")
print(f"单侧p值: {p_value_one_sided:.6f}")

# 双侧检验
z_stat_two, p_value_two_sided = proportions_ztest(count, nobs, alternative='two-sided')
print(f"双侧p值: {p_value_two_sided:.6f}")

# 显著性水平
alpha = 0.05
print(f"\n显著性水平 α = {alpha}")
if p_value_one_sided < alpha:
    print(f"[统计决策] 拒绝原假设H0 (p={p_value_one_sided:.6f} < {alpha})")
    print("   结论: 实验组B的转化率显著高于对照组A")
else:
    print(f"[统计决策] 无法拒绝原假设H0 (p={p_value_one_sided:.6f} >= {alpha})")
    print("   结论: 没有足够证据表明实验组B的转化率显著高于对照组A")

# ==================== 卡方检验 ====================
print("\n【第3部分：卡方检验】")
# 构建列联表
contingency_table = np.array([
    [control_conversions, control_visitors - control_conversions],
    [treatment_conversions, treatment_visitors - treatment_conversions]
])
chi2, p_value_chi2, dof, expected = stats.chi2_contingency(contingency_table, correction=False)
print(f"卡方统计量: {chi2:.4f}")
print(f"自由度: {dof}")
print(f"卡方检验p值: {p_value_chi2:.6f}")

if p_value_chi2 < alpha:
    print(f"[卡方检验结论] 拒绝H0，两组转化率存在显著差异")
else:
    print(f"[卡方检验结论] 无法拒绝H0，两组转化率无显著差异")

# ==================== 置信区间计算（扩展） ====================
print("\n【扩展分析1：转化率置信区间】")
# 95%置信区间
control_ci = proportion_confint(control_conversions, control_visitors, alpha=0.05, method='normal')
treatment_ci = proportion_confint(treatment_conversions, treatment_visitors, alpha=0.05, method='normal')
print(f"对照组A 95%置信区间: [{control_ci[0]:.4f}, {control_ci[1]:.4f}] ([{control_ci[0]*100:.2f}%, {control_ci[1]*100:.2f}%])")
print(f"实验组B 95%置信区间: [{treatment_ci[0]:.4f}, {treatment_ci[1]:.4f}] ([{treatment_ci[0]*100:.2f}%, {treatment_ci[1]*100:.2f}%])")

# 提升的置信区间
se_diff = np.sqrt(control_cr*(1-control_cr)/control_visitors + treatment_cr*(1-treatment_cr)/treatment_visitors)
diff = treatment_cr - control_cr
diff_ci = (diff - 1.96*se_diff, diff + 1.96*se_diff)
print(f"绝对提升95%置信区间: [{diff_ci[0]*100:.2f}%, {diff_ci[1]*100:.2f}%]")

# ==================== 统计功效分析（扩展） ====================
print("\n【扩展分析2：统计功效分析】")
# 计算当前实验的统计功效
effect_size = proportion_effectsize(treatment_cr, control_cr)
power_analysis = NormalIndPower()
current_power = power_analysis.solve_power(effect_size=effect_size, nobs1=control_visitors, 
                                           ratio=treatment_visitors/control_visitors, 
                                           alpha=alpha, alternative='larger')
print(f"当前效应量(Cohen's h): {effect_size:.4f}")
print(f"当前实验统计功效(1-β): {current_power:.4f} ({current_power*100:.2f}%)")

# 计算所需最小样本量
required_n_per_group = power_analysis.solve_power(effect_size=effect_size, power=0.8, 
                                                  alpha=alpha, ratio=1, alternative='larger')
print(f"\n功效=80%时每组所需样本量: {int(np.ceil(required_n_per_group))}")
print(f"功效=90%时每组所需样本量: {int(np.ceil(power_analysis.solve_power(effect_size=effect_size, power=0.9, alpha=alpha, ratio=1, alternative='larger')))}")

# ==================== 第一类错误和第二类错误分析 ====================
print("\n【扩展分析3：错误概率分析】")
print(f"第一类错误概率(α): {alpha} ({alpha*100}%)")
beta = 1 - current_power
print(f"第二类错误概率(β): {beta:.4f} ({beta*100:.2f}%)")
print(f"统计功效(1-β): {current_power:.4f} ({current_power*100:.2f}%)")

# ==================== 可视化 ====================
print("\n【生成可视化图表...】")

# 图1：转化率对比柱状图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# 柱状图
groups = ['对照组A\n(原UI)', '实验组B\n(新UI)']
conversion_rates = [control_cr*100, treatment_cr*100]
colors = ['#3498db', '#e74c3c']
bars = ax1.bar(groups, conversion_rates, color=colors, width=0.6, edgecolor='black', linewidth=1.2)

# 添加数值标签
for bar in bars:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 0.1,
             f'{height:.2f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')

# 添加误差棒
yerr = [(control_cr - control_ci[0])*100, (treatment_cr - treatment_ci[0])*100]
ax1.errorbar(groups, conversion_rates, yerr=yerr, fmt='none', color='black', capsize=8, linewidth=1.5)

ax1.set_ylabel('购买转化率 (%)', fontsize=12, fontweight='bold')
ax1.set_title('A/B测试转化率对比\n(误差棒表示95%置信区间)', fontsize=14, fontweight='bold', pad=20)
ax1.set_ylim(0, max(conversion_rates) + 2)
ax1.grid(axis='y', alpha=0.3)

# 添加显著性标记
if p_value_one_sided < 0.001:
    sig_text = '*** p < 0.001'
elif p_value_one_sided < 0.01:
    sig_text = '** p < 0.01'
elif p_value_one_sided < 0.05:
    sig_text = '* p < 0.05'
else:
    sig_text = 'n.s. (不显著)'

ax1.text(0.5, max(conversion_rates) + 1.2, sig_text, ha='center', fontsize=11, 
         bbox=dict(facecolor='yellow', alpha=0.3, pad=3))

# 图2：样本量与功效关系曲线
effect_sizes = [proportion_effectsize(control_cr + 0.01, control_cr),
                proportion_effectsize(control_cr + 0.02, control_cr),
                proportion_effectsize(control_cr + 0.03, control_cr)]
sample_sizes = np.arange(500, 5000, 100)

for es, label, ls in zip(effect_sizes, ['1%提升', '2%提升', '3%提升'], ['-', '--', '-.']):
    powers = [power_analysis.solve_power(effect_size=es, nobs1=n, alpha=alpha, alternative='larger') 
              for n in sample_sizes]
    ax2.plot(sample_sizes, powers, label=label, linestyle=ls, linewidth=2)

ax2.axhline(y=0.8, color='red', linestyle=':', linewidth=2, label='80%功效阈值')
ax2.axvline(x=control_visitors, color='gray', linestyle=':', linewidth=2, label=f'当前样本量(n={control_visitors})')
ax2.scatter(control_visitors, current_power, color='red', s=100, zorder=5)
ax2.annotate(f'当前功效: {current_power*100:.1f}%', 
             xy=(control_visitors, current_power), xytext=(control_visitors+200, current_power-0.1),
             arrowprops=dict(arrowstyle='->', color='red'), fontsize=10, color='red')

ax2.set_xlabel('每组样本量', fontsize=12, fontweight='bold')
ax2.set_ylabel('统计功效 (1-β)', fontsize=12, fontweight='bold')
ax2.set_title('不同效应量下样本量与统计功效关系', fontsize=14, fontweight='bold', pad=20)
ax2.legend(fontsize=10)
ax2.grid(alpha=0.3)
ax2.set_ylim(0, 1.05)

plt.tight_layout()
output_image_path = OUTPUT_DIR / f"ab_test_results_{RUN_TIMESTAMP}.png"
plt.savefig(output_image_path, dpi=300, bbox_inches='tight')
print(f"[完成] 图表已保存为: {output_image_path}")

# ==================== 业务影响评估（扩展） ====================
print("\n【扩展分析4：业务影响评估】")
# 假设月访客量
monthly_visitors = 50000
monthly_control = monthly_visitors * control_cr
monthly_treatment = monthly_visitors * treatment_cr
monthly_lift = monthly_treatment - monthly_control
print(f"假设月均访客50,000人:")
print(f"对照组月购买量: {monthly_control:.0f}")
print(f"实验组月购买量: {monthly_treatment:.0f}")
print(f"每月新增购买: {monthly_lift:.0f}")
print(f"相对提升: {lift:.2f}%")

# ==================== 总结 ====================
print("\n" + "="*60)
print("分析总结")
print("="*60)
print(f"1. 实验组B转化率({treatment_cr*100:.2f}%)比对照组A({control_cr*100:.2f}%)提升了{lift:.2f}%")
print(f"2. 单侧Z检验p值={p_value_one_sided:.6f}，在α=0.05水平下{'显著' if p_value_one_sided < alpha else '不显著'}")
print(f"3. 当前实验统计功效为{current_power*100:.1f}%，{'达到' if current_power >= 0.8 else '未达到'}80%的常规标准")
print(f"4. 若要达到80%功效检测到当前提升，每组需要约{int(np.ceil(required_n_per_group))}个样本")
print("="*60)

# 保存结果到CSV
results_df = pd.DataFrame({
    '指标': ['对照组访客数', '对照组转化数', '对照组转化率', '实验组访客数', '实验组转化数', '实验组转化率',
            '相对提升', 'Z统计量', '单侧p值', '双侧p值', '卡方统计量', '卡方p值', '统计功效', '所需样本量(80%功效)'],
    '数值': [control_visitors, control_conversions, f'{control_cr*100:.2f}%',
            treatment_visitors, treatment_conversions, f'{treatment_cr*100:.2f}%',
            f'{lift:.2f}%', f'{z_stat:.4f}', f'{p_value_one_sided:.6f}', f'{p_value_two_sided:.6f}',
            f'{chi2:.4f}', f'{p_value_chi2:.6f}', f'{current_power*100:.2f}%', int(np.ceil(required_n_per_group))]
})
output_csv_path = OUTPUT_DIR / f"ab_test_results_{RUN_TIMESTAMP}.csv"
results_df.to_csv(output_csv_path, index=False, encoding='utf-8-sig')
print(f"[完成] 结果数据已保存为: {output_csv_path}")
