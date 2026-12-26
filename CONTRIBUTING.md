# Contributing

感谢你对本项目的关注。欢迎提交 bug 修复、文档改进、测试用例和可复现性改进。

## 开始之前

1. Fork 本仓库并创建独立分支。
2. 阅读 [README](README.md) 和 [复现清单](docs/REPRODUCIBILITY.md)。
3. 不要提交 API 密钥、模型权重、仿真输出、视频或第三方资产。
4. 对行为变化补充测试或离线回放证据。

## 本地检查

```bash
python3 -m compileall -q brain configs learning navigation perception scripts sim tests vlm
python3 -m unittest discover -s tests
```

完整测试需要 NumPy、OpenCV、PyTorch、PyYAML、Pillow，以及 Isaac Sim 和 ROS 2 运行环境。提交前请运行你环境中可用的检查，并在 PR 中说明跳过的测试及原因。

## Pull Request

PR 描述请包含以下内容：

- 变更目的和影响范围
- 运行环境和关键配置
- 复现命令
- 测试结果
- 如果涉及实验结果，请提供配置文件、随机种子、指标定义和日志位置

请保持一个 PR 聚焦于一个主题。涉及 API、任务协议、传感器输入或奖励函数的变更，应同步更新 `docs/` 和相关配置。

## 代码风格

沿用现有 Python 模块结构和命名方式。避免把机器本地绝对路径写入代码和配置。新代码应优先提供纯 Python 的离线测试，仿真依赖通过显式入口加载。
