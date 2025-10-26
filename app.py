"""
Web应用程序 - 模型对比和可视化界面
功能：
1. 加载三个模型（base, checkpoint, sft）
2. 实时生成和对比
3. 分词可视化
4. Token概率可视化
5. 交互式界面
"""

from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
import numpy as np
import logging
from typing import Dict, List, Any
import os
import threading
import time

app = Flask(__name__)
app.config['SECRET_KEY'] = 'sft_course_demo'
socketio = SocketIO(app, cors_allowed_origins="*")

# 全局变量存储模型
models = {}
tokenizers = {}
model_names = ['base', 'checkpoint', 'sft']

class ModelManager:
    """模型管理器"""
    
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.loaded_models = {}
        self.loaded_tokenizers = {}
    
    def load_model(self, model_path: str, model_name: str):
        """加载指定模型"""
        try:
            logging.info(f"正在加载 {model_name} 模型: {model_path}")
            
            # 加载分词器
            tokenizer = AutoTokenizer.from_pretrained(
                model_path, 
                trust_remote_code=True,
                use_fast=True
            )
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            
            # 加载模型
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                device_map="auto",
                trust_remote_code=True,
                torch_dtype=torch.bfloat16
            )
            model.eval()
            
            self.loaded_models[model_name] = model
            self.loaded_tokenizers[model_name] = tokenizer
            
            logging.info(f"{model_name} 模型加载成功")
            return True
            
        except Exception as e:
            logging.error(f"加载 {model_name} 模型失败: {e}")
            return False
    
    def generate_text(self, model_name: str, prompt: str, max_length: int = 100) -> Dict[str, Any]:
        """生成文本"""
        if model_name not in self.loaded_models:
            return {"error": f"模型 {model_name} 未加载"}
        
        try:
            model = self.loaded_models[model_name]
            tokenizer = self.loaded_tokenizers[model_name]
            
            # 编码输入
            inputs = tokenizer.encode(prompt, return_tensors="pt").to(model.device)
            
            # 生成
            with torch.no_grad():
                outputs = model.generate(
                    inputs,
                    max_length=len(inputs[0]) + max_length,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id
                )
            
            # 解码
            generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            new_text = generated_text[len(prompt):]
            
            return {
                "prompt": prompt,
                "generated": new_text,
                "full_text": generated_text
            }
            
        except Exception as e:
            return {"error": str(e)}
    
    def get_token_probabilities(self, model_name: str, text: str) -> Dict[str, Any]:
        """获取token概率"""
        if model_name not in self.loaded_models:
            return {"error": f"模型 {model_name} 未加载"}
        
        try:
            model = self.loaded_models[model_name]
            tokenizer = self.loaded_tokenizers[model_name]
            
            # 分词
            tokens = tokenizer.tokenize(text)
            token_ids = tokenizer.encode(text, return_tensors="pt").to(model.device)
            
            # 获取logits
            with torch.no_grad():
                outputs = model(token_ids)
                logits = outputs.logits[0]  # [seq_len, vocab_size]
            
            # 计算概率
            probabilities = torch.softmax(logits, dim=-1)
            
            # 获取每个token的概率
            token_probs = []
            for i, token_id in enumerate(token_ids[0][:-1]):  # 除了最后一个token
                next_token_id = token_ids[0][i + 1]
                prob = probabilities[i, next_token_id].item()
                
                token_info = {
                    "position": i,
                    "token": tokenizer.decode([token_id.item()]),
                    "token_id": token_id.item(),
                    "next_token": tokenizer.decode([next_token_id.item()]),
                    "next_token_id": next_token_id.item(),
                    "probability": prob,
                    "log_probability": np.log(prob) if prob > 0 else -np.inf
                }
                token_probs.append(token_info)
            
            return {
                "text": text,
                "tokens": tokens,
                "token_probabilities": token_probs
            }
            
        except Exception as e:
            return {"error": str(e)}

# 初始化模型管理器
model_manager = ModelManager()

@app.route('/')
def index():
    """主页"""
    return render_template('index.html')

@app.route('/api/models/status')
def model_status():
    """获取模型加载状态"""
    status = {}
    for name in model_names:
        status[name] = name in model_manager.loaded_models
    return jsonify(status)

@app.route('/api/models/load', methods=['POST'])
def load_model():
    """加载模型"""
    data = request.json
    model_name = data.get('model_name')
    model_path = data.get('model_path')
    
    if not model_name or not model_path:
        return jsonify({"error": "缺少模型名称或路径"}), 400
    
    success = model_manager.load_model(model_path, model_name)
    
    if success:
        return jsonify({"message": f"模型 {model_name} 加载成功"})
    else:
        return jsonify({"error": f"模型 {model_name} 加载失败"}), 500

@app.route('/api/generate', methods=['POST'])
def generate():
    """生成文本"""
    data = request.json
    prompt = data.get('prompt', '')
    max_length = data.get('max_length', 100)
    
    results = {}
    for model_name in model_names:
        if model_name in model_manager.loaded_models:
            result = model_manager.generate_text(model_name, prompt, max_length)
            results[model_name] = result
    
    return jsonify(results)

@app.route('/api/tokenize', methods=['POST'])
def tokenize_text():
    """分词和概率分析"""
    data = request.json
    text = data.get('text', '')
    
    if not text:
        return jsonify({"error": "缺少文本输入"}), 400
    
    results = {}
    for model_name in model_names:
        if model_name in model_manager.loaded_models:
            result = model_manager.get_token_probabilities(model_name, text)
            results[model_name] = result
    
    return jsonify(results)

@socketio.on('connect')
def handle_connect():
    """客户端连接"""
    emit('status', {'message': '已连接到服务器'})

@socketio.on('stream_generate')
def handle_stream_generate(data):
    """流式生成"""
    prompt = data.get('prompt', '')
    max_length = data.get('max_length', 50)
    
    def generate_stream():
        for model_name in model_names:
            if model_name in model_manager.loaded_models:
                # 这里可以实现真正的流式生成
                result = model_manager.generate_text(model_name, prompt, max_length)
                socketio.emit('stream_result', {
                    'model_name': model_name,
                    'result': result
                })
                time.sleep(0.5)  # 模拟生成延迟
    
    # 在后台线程中生成
    thread = threading.Thread(target=generate_stream)
    thread.start()

if __name__ == '__main__':
    # 设置日志
    logging.basicConfig(level=logging.INFO)
    
    # 启动应用
    print("正在启动Web应用...")
    print("请在浏览器中访问: http://127.0.0.1:5000")
    
    socketio.run(app, host='127.0.0.1', port=5000, debug=False)
