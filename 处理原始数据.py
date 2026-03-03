import pandas as pd
import os

# 定义基础路径
base_dir = r'C:\Users\25228\Desktop\data_raw\new_data\5'

# 定义文件夹路径
folder_path = base_dir  # 替换为你的文件夹路径

# 遍历文件夹中的所有CSV文件
for file_name in os.listdir(folder_path):
    if file_name.endswith('.csv'):
        # 构建完整的文件路径
        input_file = os.path.join(folder_path, file_name)

        # 读取CSV文件，跳过第一行（列名）
        df = pd.read_csv(input_file, header=0)

        # 提取第五列数据（列索引从0开始，所以第五列是4）
        column_data = df.iloc[:, 3]

        # 将数据重塑为1024列*n行的格式
        n = len(column_data) // 1024
        reshaped_data = column_data.values.reshape(n, 1024)

        # 获取原始文件名的最后5个字符
        last_five_chars = file_name[-9:-4]  # 假设文件名以 ".csv" 结尾

        # 构建输出文件路径，文件名为output加上原始文件名的最后5个字符
        output_file = os.path.join(folder_path, f'output_{last_five_chars}.csv')

        # 将重塑后的数据保存为新的CSV文件
        output_df = pd.DataFrame(reshaped_data)
        output_df.to_csv(output_file, index=False, header=False)

        print(f"文件 {file_name} 已成功提取并保存到 {output_file}")