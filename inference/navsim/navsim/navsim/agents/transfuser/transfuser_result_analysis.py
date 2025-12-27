import pandas as pd

# 定义文件路径
csv_file_path = "/mnt/vdb1/hongxiao.yu/logs/navsim/exp/transfuser_agent_eval/2024.11.19.10.55.11/2024.11.19.11.13.19.csv"
output_txt_file_path = "./tokens_with_zero_score.txt"

# 读取CSV文件
df = pd.read_csv(csv_file_path)

# 筛选出score为0的行
filtered_df = df[df['score'] == 0]

# 提取token列的值
tokens = filtered_df['token'].tolist()

# 将token值写入TXT文件
with open(output_txt_file_path, 'w') as f:
    for token in sorted(tokens):
        f.write(f"{token}\n")

print(f"Tokens with score 0 have been written to {output_txt_file_path}")