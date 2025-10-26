# 🚀 课前训练执行指南

本文档提供详细的课前准备步骤和训练执行命令，确保上课时能够顺利演示训练效果。

---

## 📋 准备工作检查清单

### 必做任务 ✅
- [ ] 环境依赖安装完成
- [ ] 数据集和模型路径验证
- [ ] LoRA训练完成（2-3小时）
- [ ] Web界面测试通过
- [ ] 准备演示案例和截图

### 可选任务 ⭐
- [ ] 全参数微调训练（4-6小时，用于对比）
- [ ] 准备不同参数的实验对比
- [ ] 录制训练过程视频

---

## 🎯 快速执行路线（最短路径）

如果时间紧张，按照以下顺序执行核心步骤：

```bash
# 总耗时：约 2.5-3.5 小时

# 1. 环境测试（5分钟）
cd /data/tianjh/work/course_SFT
python test_modules.py

# 2. LoRA训练（2-3小时）
./start_training.sh lora

# 3. Web界面测试（10分钟）
python app.py  # 在浏览器测试并截图

# 4. 准备演示数据（10分钟）
# 测试几个prompt并记录效果
```

---

## 📝 详细执行步骤

### 步骤1：环境检查和安装（10-20分钟）

#### 1.1 进入项目目录

```bash
cd /data/tianjh/work/course_SFT
```

#### 1.2 检查Python环境

```bash
# 检查Python版本（需要3.8+）
python --version

# 推荐使用conda环境
# conda create -n sft_course python=3.10
# conda activate sft_course
```

#### 1.3 安装依赖包

```bash
# 安装所有依赖
pip install -r requirements.txt

# 如果下载慢，使用国内镜像
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

**预期安装的主要包：**
- `torch >= 2.0.0`
- `transformers >= 4.35.0`
- `peft >= 0.6.0`
- `accelerate >= 0.24.0`
- `flask >= 2.3.0`

#### 1.4 验证GPU环境

```bash
# 检查CUDA是否可用
python -c "import torch; print(f'CUDA可用: {torch.cuda.is_available()}')"

# 检查GPU数量和型号
python -c "
import torch
if torch.cuda.is_available():
    print(f'GPU数量: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'GPU {i}: {torch.cuda.get_device_name(i)}')
        props = torch.cuda.get_device_properties(i)
        print(f'  显存: {props.total_memory / 1e9:.1f} GB')
else:
    print('未检测到GPU')
"
```

**预期输出示例：**
```
CUDA可用: True
GPU数量: 1
GPU 0: NVIDIA GeForce RTX 3090
  显存: 24.0 GB
```

#### 1.5 运行模块测试

```bash
# 运行测试脚本
python test_modules.py
```

**预期输出：**
```
🧪 测试1: 导入核心模块... ✅
🧪 测试2: 加载配置文件... ✅
🧪 测试3: 验证数据集路径... ✅
🧪 测试4: 验证模型路径... ✅
🧪 测试5: 测试GPU可用性... ✅
🎉 所有测试通过！
```

---

### 步骤2：验证数据集和模型（5分钟）

#### 2.1 检查数据集

```bash
# 验证Lima数据集存在
ls -lh /data/tianjh/work/dataset/lima/

# 查看数据集大小
wc -l /data/tianjh/work/dataset/lima/train.jsonl
wc -l /data/tianjh/work/dataset/lima/test.jsonl

# 预览数据格式
head -1 /data/tianjh/work/dataset/lima/train.jsonl | python -m json.tool
```

**预期输出：**
```
train.jsonl: ~1,000 行
test.jsonl: ~300 行

数据格式示例：
{
  "conversations": [
    "用户的问题...",
    "助手的回答..."
  ],
  "source": "数据来源"
}
```

#### 2.2 检查模型文件

```bash
# 检查Base模型
ls -lh /data/tianjh/work/models/Qwen3/0.6B-Base/

# 检查SFT模型（用于对比）
ls -lh /data/tianjh/work/models/Qwen3/0.6B/

# 验证必要文件存在
python -c "
import os
base_model = '/data/tianjh/work/models/Qwen3/0.6B-Base'
required_files = ['config.json', 'model.safetensors', 'tokenizer.json']
for f in required_files:
    path = os.path.join(base_model, f)
    exists = '✅' if os.path.exists(path) else '❌'
    print(f'{exists} {f}')
"
```

**预期输出：**
```
✅ config.json
✅ model.safetensors
✅ tokenizer.json
```

---

### 步骤3：LoRA训练（2-3小时）⭐核心步骤⭐

#### 3.1 使用启动脚本训练（推荐）

```bash
# 使用启动脚本，会自动检查环境
./start_training.sh lora
```

**脚本会自动完成：**
1. ✅ 检查Python和PyTorch环境
2. ✅ 验证GPU可用性
3. ✅ 检查数据集和模型路径
4. ✅ 显示训练配置摘要
5. ✅ 估算训练时间
6. ✅ 启动训练并记录日志

#### 3.2 直接使用Python命令训练

```bash
# 如果启动脚本有问题，直接运行Python
python train.py --config config.json
```

#### 3.3 后台运行训练（推荐）

如果需要后台运行，使用以下命令：

```bash
# 使用nohup后台运行
nohup python train.py --config config.json > training.log 2>&1 &

# 记录进程ID
echo $! > train.pid

# 实时查看训练日志
tail -f training.log

# 如果需要停止训练
kill $(cat train.pid)
```

#### 3.4 使用screen或tmux（更推荐）

```bash
# 创建screen会话
screen -S sft_training

# 在screen中启动训练
cd /data/tianjh/work/course_SFT
python train.py --config config.json

# 按 Ctrl+A，然后按 D 断开会话（训练继续运行）

# 重新连接会话查看进度
screen -r sft_training

# 列出所有会话
screen -ls
```

#### 3.5 训练过程监控

**打开新终端，实时查看日志：**

```bash
# 查看最新的训练日志
tail -f logs/training_*.log

# 监控GPU使用情况
watch -n 1 nvidia-smi

# 查看训练进度（如果使用了启动脚本）
grep -E "Epoch|loss|完成" logs/training_*.log | tail -20
```

#### 3.6 预期训练输出

**训练开始时：**
```
🚀 开始训练
总epochs: 3
每epoch步数: 64

==================================================
Epoch 1/3
==================================================
Epoch 1: 100%|████████| 64/64 [XX:XX<00:00, loss=2.34, lr=3.2e-05]
验证Loss: 2.15
✅ 保存最佳模型

==================================================
Epoch 2/3
==================================================
Epoch 2: 100%|████████| 64/64 [XX:XX<00:00, loss=1.12, lr=4.8e-05]
验证Loss: 1.08
✅ 保存最佳模型

==================================================
Epoch 3/3
==================================================
Epoch 3: 100%|████████| 64/64 [XX:XX<00:00, loss=0.89, lr=2.1e-05]
验证Loss: 0.95
✅ 保存最佳模型

🎉 训练完成！
模型保存在: ./checkpoints
```

**关键指标：**
- **Loss应该逐渐下降**：从 2.5-3.0 降到 0.8-1.2
- **学习率先上升后下降**：warmup阶段上升，之后线性衰减
- **每个epoch大约40-60分钟**（取决于GPU性能）

#### 3.7 训练时间估算

| GPU型号 | 训练时间（3 epochs） | 说明 |
|---------|---------------------|------|
| RTX 3090 (24GB) | 2-2.5小时 | 推荐 |
| RTX 4090 (24GB) | 1.5-2小时 | 最快 |
| A100 (40GB) | 1.5-2小时 | 数据中心GPU |
| RTX 3080 (10GB) | 3-3.5小时 | 显存可能紧张 |
| V100 (16GB) | 2.5-3小时 | 较老的GPU |

**显存占用估算：**
- LoRA训练：约 8-12 GB
- 全参数微调：约 18-22 GB

---

### 步骤4：验证训练结果（5分钟）

#### 4.1 检查保存的模型

```bash
# 查看checkpoint目录
ls -lh checkpoints/

# 应该包含以下目录：
# - best_model/      (验证集最佳模型)
# - final_model/     (最终模型)
# - checkpoint-500/  (第500步的检查点，可选)
```

#### 4.2 查看训练报告

```bash
# 如果生成了训练报告
cat checkpoints/training_report.json
```

**预期内容：**
```json
{
  "final_train_loss": 0.95,
  "final_eval_loss": 0.98,
  "best_eval_loss": 0.95,
  "total_training_time": "2h 15m",
  "total_steps": 768,
  "num_epochs": 3
}
```

#### 4.3 验证模型文件完整性

```bash
# 检查best_model目录
ls -lh checkpoints/best_model/

# 必须包含的文件
python -c "
import os
model_dir = 'checkpoints/best_model'
required = ['adapter_config.json', 'adapter_model.safetensors']
for f in required:
    exists = '✅' if os.path.exists(os.path.join(model_dir, f)) else '❌'
    print(f'{exists} {f}')
"
```

**LoRA模型应该包含：**
- `adapter_config.json` - LoRA配置
- `adapter_model.safetensors` - LoRA权重（很小，几十MB）

#### 4.4 快速测试模型

```bash
# 快速测试模型是否可以加载
python -c "
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

print('加载基础模型...')
base_model = AutoModelForCausalLM.from_pretrained(
    '/data/tianjh/work/models/Qwen3/0.6B-Base',
    trust_remote_code=True,
    device_map='auto'
)

print('加载LoRA权重...')
model = PeftModel.from_pretrained(base_model, 'checkpoints/best_model')

print('✅ 模型加载成功！')
print(f'可训练参数: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}')
"
```

---

### 步骤5：Web界面测试（10分钟）

#### 5.1 启动Web应用

```bash
# 启动Flask应用
python app.py

# 默认端口: 5000
# 访问: http://127.0.0.1:5000
```

**预期输出：**
```
 * Running on http://127.0.0.1:5000
 * Debug mode: on
```

#### 5.2 在浏览器中测试

打开浏览器访问：`http://127.0.0.1:5000`

**测试步骤：**

1. **加载三个模型：**
   - **Base模型**：`/data/tianjh/work/models/Qwen3/0.6B-Base`
   - **训练的Checkpoint**：`./checkpoints/best_model`
   - **官方SFT模型**：`/data/tianjh/work/models/Qwen3/0.6B`

2. **测试文本生成对比：**

输入提示词，点击"生成文本"，观察三个模型的输出差异。

**推荐测试提示词：**

```
提示1: 请介绍一下人工智能的发展历程。

提示2: 用Python写一个计算斐波那契数列的函数。

提示3: 如何学好深度学习？请给出具体建议。

提示4: 解释一下什么是LoRA微调技术。

提示5: 请总结量子计算的核心概念。
```

3. **测试Token分析：**
   - 在"Token分析"区域输入文本：`今天天气很好`
   - 点击"分析Tokens"
   - 点击某个token，查看三个模型的预测概率对比

#### 5.3 截图保存效果

**需要截图的内容：**
1. ✅ 文本生成对比（至少3个不同prompt）
2. ✅ Token概率分析示例
3. ✅ 显示明显差异的案例

**命名建议：**
```
demo_screenshot_1_基础问答.png
demo_screenshot_2_代码生成.png
demo_screenshot_3_专业领域.png
demo_screenshot_4_token分析.png
```

#### 5.4 记录典型案例

创建一个记录文件：

```bash
cat > demo_cases.md << 'EOF'
# 演示案例记录

## 案例1：基础问答

**Prompt:** 请介绍一下人工智能

**Base模型输出:**
[记录输出...]

**Checkpoint输出:**
[记录输出...]

**SFT模型输出:**
[记录输出...]

**观察:** Checkpoint相比Base更能遵循指令...

---

## 案例2：代码生成

**Prompt:** 用Python写一个快速排序

[记录三个模型的输出...]

---

## 案例3：专业知识

**Prompt:** 解释LoRA原理

[记录三个模型的输出...]

EOF
```

---

### 步骤6：准备演示数据（10分钟）

#### 6.1 准备测试提示词列表

```bash
cat > demo_prompts.txt << 'EOF'
# 基础对话测试
你好，请介绍一下自己。
今天天气怎么样？

# 知识问答测试
请解释什么是机器学习？
深度学习和机器学习有什么区别？
什么是监督学习？

# 代码生成测试
用Python写一个快速排序算法。
如何用Python读取CSV文件？
写一个计算质数的函数。

# 专业领域测试
解释一下Transformer的自注意力机制。
什么是LoRA微调技术？
如何防止模型过拟合？

# 创意生成测试
写一首关于春天的诗。
讲一个关于人工智能的故事。

# 长文本测试
请详细介绍深度学习的发展历程，从感知机到现代大模型。
EOF
```

#### 6.2 批量测试并记录

```bash
# 创建测试脚本
cat > batch_test.py << 'EOF'
"""批量测试脚本"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def test_model(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        do_sample=True,
        temperature=0.7,
        top_p=0.9
    )
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response

# 加载模型
print("加载模型...")
base_model = AutoModelForCausalLM.from_pretrained(
    "/data/tianjh/work/models/Qwen3/0.6B-Base",
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(
    "/data/tianjh/work/models/Qwen3/0.6B-Base",
    trust_remote_code=True
)

checkpoint_model = PeftModel.from_pretrained(base_model, "checkpoints/best_model")

# 读取测试提示词
prompts = []
with open("demo_prompts.txt") as f:
    for line in f:
        line = line.strip()
        if line and not line.startswith("#"):
            prompts.append(line)

# 测试
print(f"测试 {len(prompts)} 个提示词...")
for i, prompt in enumerate(prompts[:5], 1):  # 只测试前5个
    print(f"\n{'='*60}")
    print(f"测试 {i}: {prompt}")
    print(f"{'='*60}")
    
    response = test_model(checkpoint_model, tokenizer, prompt)
    print(response)
    print()

print("✅ 测试完成")
EOF

# 运行批量测试
python batch_test.py > test_results.txt
```

#### 6.3 准备课堂演示清单

```bash
cat > classroom_checklist.md << 'EOF'
# 课堂演示检查清单

## 开课前30分钟检查

### 硬件环境
- [ ] 投影仪/屏幕共享测试正常
- [ ] 网络连接稳定
- [ ] GPU服务器可访问
- [ ] 备用笔记本电脑准备好（防止主机故障）

### 软件环境
- [ ] 代码编辑器打开课程目录
- [ ] 终端窗口准备好
- [ ] 浏览器打开Web界面
- [ ] 训练日志文件可以访问

### 文件准备
- [ ] config.json 配置文件可见
- [ ] 核心代码文件已打开（data_loader.py等）
- [ ] 训练日志已准备好展示
- [ ] checkpoint目录包含训练好的模型

### 演示数据
- [ ] demo_prompts.txt 提示词列表
- [ ] demo_cases.md 典型案例记录
- [ ] 截图文件保存在易访问位置
- [ ] test_results.txt 批量测试结果

### 备份材料
- [ ] PPT或演示文稿（理论部分）
- [ ] 白板笔和纸笔（画图讲解）
- [ ] 打印的关键代码片段（防止投影问题）
- [ ] U盘备份所有材料

## 演示流程检查

### 第一部分：理论讲解（30分钟）
- [ ] PPT/白板材料准备
- [ ] LoRA原理图示
- [ ] 训练流程图

### 第二部分：代码讲解（60分钟）
- [ ] config.json 可以打开
- [ ] data_loader.py 代码清晰可见
- [ ] model_loader.py 代码清晰可见
- [ ] trainer.py 核心逻辑已标注
- [ ] train.py 主脚本可执行

### 第三部分：效果演示（20分钟）
- [ ] Web应用可以启动
- [ ] 三个模型可以加载
- [ ] 测试提示词列表准备好
- [ ] 对比案例截图可展示

### 第四部分：总结答疑（10分钟）
- [ ] 总结PPT/板书准备
- [ ] 常见问题答案准备
- [ ] 课后资料链接准备

## 紧急预案

### 如果训练未完成
- [ ] 使用官方SFT模型代替checkpoint
- [ ] 解释为什么提前训练的重要性
- [ ] 展示训练日志和预期效果

### 如果Web界面有问题
- [ ] 使用命令行直接测试模型
- [ ] 展示保存的截图
- [ ] 讲解代码逻辑即可

### 如果GPU不可用
- [ ] 使用CPU演示（会很慢，提前说明）
- [ ] 重点讲解代码实现
- [ ] 展示已保存的训练结果

EOF
```

---

### 步骤7：（可选）全参数微调（4-6小时）

如果时间和资源允许，可以运行全参数微调作为对比。

#### 7.1 启动全参数训练

```bash
# 使用全参数配置
./start_training.sh full

# 或直接运行
python train.py --config config_full.json
```

#### 7.2 全参数训练注意事项

**配置差异（config_full.json）：**
```json
{
  "training": {
    "mode": "full",
    "learning_rate": 1e-5,      // 更小的学习率
    "batch_size": 2,            // 更小的batch
    "gradient_accumulation_steps": 8,
    "num_epochs": 2             // 更少的epochs
  },
  "output": {
    "output_dir": "./checkpoints_full"
  }
}
```

**资源需求：**
- 显存需求：18-22 GB
- 训练时间：4-6小时（比LoRA慢2倍）
- 保存空间：约1.2 GB（完整模型权重）

**是否必须：**
- ❌ **不是必须的**
- 课程重点是LoRA训练
- 全参数微调主要用于效果对比
- 如果时间紧张可以跳过

---

## 🎯 训练完成后的验收标准

### 必须达成的目标 ✅

1. **LoRA训练成功完成**
   - [ ] `checkpoints/best_model/` 目录存在
   - [ ] 包含 `adapter_model.safetensors` 文件
   - [ ] 训练日志显示loss从2.5+降到1.0左右

2. **Web界面可以正常工作**
   - [ ] 可以加载三个模型
   - [ ] 文本生成功能正常
   - [ ] Token分析功能正常

3. **效果对比明显**
   - [ ] Base模型和Checkpoint有可见差异
   - [ ] Checkpoint能更好地遵循指令
   - [ ] 至少准备3个典型对比案例

4. **演示材料齐全**
   - [ ] 训练日志可读
   - [ ] 效果截图已保存
   - [ ] 测试提示词列表准备好

### 效果评估标准

**优秀（A级）：**
- Loss降到0.8-1.0
- Checkpoint明显优于Base模型
- 指令跟随能力显著提升
- 生成质量接近官方SFT模型

**良好（B级）：**
- Loss降到1.0-1.3
- Checkpoint相比Base有改善
- 部分指令能够正确跟随

**及格（C级）：**
- Loss降到1.3-1.8
- Checkpoint相比Base有轻微改善
- 至少在一些简单任务上表现更好

**需要重新训练（F）：**
- Loss没有明显下降或反而上升
- Checkpoint效果不如Base
- 生成质量严重下降

---

## 🚨 常见问题和解决方案

### 问题1：CUDA Out of Memory (OOM)

**症状：**
```
RuntimeError: CUDA out of memory. Tried to allocate XX GB
```

**解决方案：**
```bash
# 方案1：减小batch size
# 修改config.json
"batch_size": 2,  # 从4改为2
"gradient_accumulation_steps": 8  # 从4改为8

# 方案2：使用4bit量化
python train.py --config config.json --use_4bit

# 方案3：减小max_length
"max_length": 1024  # 从2048改为1024
```

### 问题2：训练Loss不下降

**可能原因：**
1. 学习率太大或太小
2. 数据质量问题
3. 模型初始化问题

**解决方案：**
```bash
# 调整学习率
"learning_rate": 2e-5  # 从5e-5降低

# 检查数据格式
python -c "
import json
with open('/data/tianjh/work/dataset/lima/train.jsonl') as f:
    for i, line in enumerate(f):
        if i < 3:
            data = json.loads(line)
            print(json.dumps(data, ensure_ascii=False, indent=2))
"

# 减少训练数据测试
# 只用前100条数据快速验证
head -100 /data/tianjh/work/dataset/lima/train.jsonl > /tmp/test_train.jsonl
# 修改config.json的train_file路径测试
```

### 问题3：训练速度很慢

**优化方案：**
```bash
# 增加num_workers
# 修改data_loader.py中的create_dataloader
num_workers=4  # 增加数据加载线程

# 使用混合精度训练（自动支持）
# 确保使用torch.bfloat16

# 减少eval频率
"eval_steps": 200  # 从100改为200

# 减少保存频率
"save_steps": 1000  # 从500改为1000
```

### 问题4：加载模型时出错

**症状：**
```
OSError: Can't load tokenizer for '/data/tianjh/work/models/...'
```

**解决方案：**
```bash
# 检查模型路径是否正确
ls -la /data/tianjh/work/models/Qwen3/0.6B-Base/

# 检查文件权限
chmod -R 755 /data/tianjh/work/models/Qwen3/

# 检查磁盘空间
df -h

# 测试手动加载
python -c "
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(
    '/data/tianjh/work/models/Qwen3/0.6B-Base',
    trust_remote_code=True
)
print('✅ Tokenizer加载成功')
"
```

### 问题5：Web界面无法访问

**解决方案：**
```bash
# 检查端口是否被占用
lsof -i :5000

# 使用其他端口
# 修改app.py最后一行
app.run(host='0.0.0.0', port=5001, debug=True)

# 检查防火墙设置
sudo ufw status

# 如果是远程服务器，使用SSH隧道
ssh -L 5000:localhost:5000 user@server
```

---

## 📊 训练时间和资源规划

### 时间规划表

| 任务 | 最快 | 平均 | 最慢 | 备注 |
|------|------|------|------|------|
| 环境安装 | 5分钟 | 15分钟 | 30分钟 | 首次安装较慢 |
| 环境验证 | 2分钟 | 5分钟 | 10分钟 | - |
| LoRA训练 | 1.5小时 | 2.5小时 | 4小时 | 取决于GPU |
| 结果验证 | 5分钟 | 10分钟 | 15分钟 | - |
| Web测试 | 5分钟 | 10分钟 | 20分钟 | - |
| 准备演示 | 10分钟 | 20分钟 | 30分钟 | - |
| **总计** | **2小时** | **3.5小时** | **5.5小时** | - |

### 建议执行时间

**最佳方案：提前1-2天准备**
- 第1天：环境搭建和LoRA训练
- 第2天：验证结果和准备演示

**紧急方案：提前半天准备**
- 上午：环境搭建和开始训练
- 下午：训练完成后验证和准备

**最紧急：课前3小时**
- 只够完成最基础的LoRA训练
- 需要一切顺利，没有容错空间
- ⚠️ 风险高，不推荐

---

## ✅ 最终检查清单（上课前1小时）

### 环境检查
- [ ] GPU可用，显存充足
- [ ] 项目目录正确
- [ ] 所有依赖已安装

### 训练产物
- [ ] `checkpoints/best_model/` 存在且完整
- [ ] 训练日志可读且显示正常训练过程
- [ ] Loss曲线符合预期

### 演示准备
- [ ] Web应用可以启动
- [ ] 三个模型都可以加载
- [ ] 至少3个对比案例准备好
- [ ] 截图已保存

### 备份方案
- [ ] 如果训练失败，有替代方案
- [ ] 如果Web失败，有命令行演示
- [ ] 关键材料有多份备份

### 课堂材料
- [ ] 理论PPT或板书准备
- [ ] 代码文件可以清晰展示
- [ ] 演示脚本准备好

---

## 🎓 总结

### 核心任务优先级

**P0（必须完成）：**
1. ✅ LoRA训练完成
2. ✅ 训练结果可用
3. ✅ 能演示基本效果

**P1（强烈建议）：**
1. ⭐ Web界面测试通过
2. ⭐ 准备3+个对比案例
3. ⭐ 训练日志可展示

**P2（可选）：**
1. 💡 全参数微调训练
2. 💡 多组参数实验对比
3. 💡 录制演示视频

### 成功的关键

1. **提前准备**：至少提前1天开始训练
2. **充分测试**：训练完成后必须验证效果
3. **备份方案**：准备多种演示方式
4. **典型案例**：准备能明显展示差异的案例
5. **熟悉流程**：提前演练完整流程

### 如果时间真的不够

**最小可行方案：**
- 使用官方SFT模型代替训练的checkpoint
- 重点讲解代码实现和原理
- 展示理论上的训练过程
- 强调实际训练的重要性

**但这样会失去：**
- ❌ 亲自训练的体验
- ❌ 看到模型提升的过程
- ❌ 调参实验的可能性

---

## 📞 紧急联系和资源

如果遇到无法解决的问题：

1. **查看详细日志**：`logs/training_*.log`
2. **检查GPU状态**：`nvidia-smi`
3. **查看系统资源**：`htop` 或 `top`
4. **搜索错误信息**：复制完整错误到搜索引擎
5. **检查GitHub Issues**：相关库的issue页面

**常用调试命令：**
```bash
# 查看完整错误栈
python train.py --config config.json 2>&1 | tee debug.log

# 使用调试模式
python train.py --config config.json --debug

# 测试小数据集
head -10 /data/tianjh/work/dataset/lima/train.jsonl > test.jsonl
# 修改config.json指向test.jsonl快速测试
```

---

祝训练顺利！如有问题，参考本文档的故障排除部分。🚀

**记住：提前准备是成功的关键！**

