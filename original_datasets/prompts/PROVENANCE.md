# Prompt 来源说明

本目录下的 JSON 文件来自官方仓库 [zjukg/TrustUQA](https://github.com/zjukg/TrustUQA)（commit `c54e2c5`）的 `structllm/prompt_/` 目录，仅拷贝评测所需的模板文件：

- `WTQ.json`
- `CronQuestion.json`
- `MetaQA/1hop.json`、`2hop.json`、`3hop.json`
- `WQSP/WQSP_name.json`、`WQSP_unname.json`

未做内容修改。官方仓库中较大的 `*_train_candidate_demo*.json` 候选示例池未纳入本目录（本实验使用 prompt 内的固定示例，不复刻动态示例检索）。
