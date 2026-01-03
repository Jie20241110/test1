from matplotlib import pyplot as plt
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# # 读取并处理房价/GDP数据
# df_main = pd.read_excel('merged_data_new.xlsx')

# # 处理待合并的年度指标数据
# df_merge = pd.read_excel('省份土地出让金统计表.xlsx')

# # 转换为长格式
# df_merge_long = df_merge.melt(
#     id_vars="地区",
#     value_vars=df_merge.columns[1:],
#     var_name="年份",
#     value_name="失业率(%)"
# )

# # 清洗年份格式
# df_merge_long["年份"] = df_merge_long["年份"].str.replace("年","").astype(int)
# df_merge_long = df_merge_long.rename(columns={"地区":"省份"})

# ## 数据合并与预处理
# # 1. 主键合并
# final_df = pd.merge(
#     df_main,
#     df_merge_long,
#     on=["省份","年份"],
#     how="left"
# )

final_df = pd.read_excel('merged_data_new1.xlsx')

# 2. 合并后数据检查
print("合并后数据维度:", final_df.shape)
print("合并后缺失值统计:\n", final_df.isnull().sum())

# 3. 缺失值处理（参考网页4[4,9,10](@ref)）
# 数值型列用中位数填充，类别型列用众数填充
for col in final_df.columns:
    if final_df[col].dtype in ['int64', 'float64']:
        final_df[col] = final_df[col].fillna(final_df[col].median())  # 中位数填充
    elif final_df[col].dtype == 'object':
        final_df[col] = final_df[col].fillna(final_df[col].mode()[0])  # 众数填充

# 4. 异常值处理（参考网页12[12,14](@ref)）
# 使用Z-score检测数值型异常值
numeric_cols = final_df.select_dtypes(include=['number']).columns
z_scores = (final_df[numeric_cols] - final_df[numeric_cols].mean()) / final_df[numeric_cols].std()
outliers = z_scores.abs() > 3

# 异常值替换为上下限值（参考网页13[13](@ref)）
for col in numeric_cols:
    q1 = final_df[col].quantile(0.25)
    q3 = final_df[col].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    final_df[col] = final_df[col].clip(lower=lower_bound, upper=upper_bound)

# 5. 数据归一化（参考网页15[15,16,17](@ref)）
# 选择需要标准化的列（示例：房价、GDP等指标）
# scale_cols = ['房价(元/㎡)', 'GDP(亿元)', '失业率(%)']
scaler = MinMaxScaler()  # 或使用StandardScaler()
final_df[final_df.columns[3:]] = scaler.fit_transform(final_df[final_df.columns[3:]])

# ===== 结果输出 =====
final_df.to_excel("merged_data_new1_processed.xlsx", index=False)
print("预处理完成，清洗后数据维度:", final_df.shape)

# 设置年份为索引
df = final_df.set_index('年份')

# 筛选省份
df = df[df['省份'] == '上海市']

# 创建画布并设置尺寸
plt.figure(figsize=(12, 6))
# 设置字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 绘制所有归一化指标曲线
for column in df.columns[1:8]:
    plt.plot(df.index, df[column], label=column, marker='o', linewidth=2)

# 添加标签与样式
plt.xlabel('年份', fontsize=12)
plt.ylabel('归一化值', fontsize=12)
plt.title('上海市主要经济指标归一化趋势对比(2010-2024)', fontsize=14)
plt.legend(loc='upper left', bbox_to_anchor=(1, 1))  # 图例置于右侧
plt.grid(linestyle='--', alpha=0.5)
plt.ylim(0, 1.1)  # 扩展Y轴范围避免顶部数据被裁剪

plt.tight_layout()
plt.show()