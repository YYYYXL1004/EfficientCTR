# 模型扩展接口

`registry.py` 将配置中的 `model` 名称映射到可导入的模型类。已接入的 DeepFM 直接来自固定版本的 FuxiCTR；此目录不复制其实现。后续可在理解对应输入和验证行为后注册 DCNv2、DIN，或在这里放自定义模型实现。

现有训练入口要求模型接收 `feature_map, **params`，遵循 FuxiCTR `BaseModel` 的设备、优化器和训练接口，`forward(batch)` 返回包含 `[batch, 1]` 预测概率的 `y_pred`。序列模型还需定义明确的历史字段、target 对齐、padding mask 和序列长度配置；不能只把任意类别字段拼成序列。

添加模型时应记录张量形状、输入来源、参数量与配置，测试前向、反向、空历史及检查点重载。GPU/AMP 的算子兼容性必须在目标设备独立验证。
