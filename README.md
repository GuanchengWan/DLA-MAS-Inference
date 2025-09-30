# Diagnose, Localize, Align: A Full-Stack Framework for Reliable LLM Multi-Agent Systems under Instruction Conflicts
*Guancheng Wan, Leixin Sun, Longxu Dou, Zitong Shi, Fang Wu, Eric Hanchen Jiang, Wenke Huang, Guibin Zhang, Hejia Geng, Xiangru Tang, Zhenfei Yin, Yizhou Sun, Wei Wang*

[![arXiv](https://img.shields.io/badge/arXiv-2509.23188-B31B1B.svg)](https://arxiv.org/abs/2509.23188)
[![Hugging Face](https://img.shields.io/badge/HuggingFace-Paper-black.svg)](https://huggingface.co/papers/2509.23188)
[![Training Stack](https://img.shields.io/badge/Repo-DLA--SAIL%20Training-0a65c7.svg)](https://github.com/GuanchengWan/DLA-SAIL-Training)
[![PDF](https://img.shields.io/badge/Paper-PDF-6f4ae6.svg)](./DLA.pdf)
[![MAS Inference](https://img.shields.io/badge/Repo-DLA--MAS%20Inference-ff9f1c.svg)](https://github.com/GuanchengWan/DLA-MAS-Inference)

![DLA MAS Inference](image.png)


## 🚀 Quickstart
### 1. Environment
```bash
conda create -n dla-mas python=3.10
conda activate dla-mas
pip install openai datasets tenacity tqdm pyyaml
```
Reuse any additional libraries required by the specific MAS variant you activate.

### 2. Configure model endpoints
Edit `model_api_configs/model_api_config.json` to point at your OpenAI-compatible endpoints:
```json
{
  "gpt-4o-mini-2024-07-18": {
    "model_list": [
      {"model_name": "gpt-4o-mini-2024-07-18", "model_url": "http://a.b.c.d:e/v1", "api_key": "YOUR_KEY"}
    ],
    "max_workers_per_model": 10
  }
}
```
- `model_url` is the REST endpoint root (compatible with OpenAI Chat Completions schema).
- Provide multiple entries in `model_list` to round-robin across replicas.

### 3. Build a test set
```bash
python datasets/build_test_dataset.py --dataset_name MMLU --num2sample 500
```
JSON files land in `datasets/data/`. Pass `--dataset_path` to source a local dataset instead of Hugging Face.

### 4. Run inference
```bash
python inference.py \
  --method_name autogen \
  --test_dataset_name MMLU \
  --model_name gpt-4o-mini-2024-07-18 \
  --model_temperature 0.3 \
  --max_budget 15.0
```
Results are streamed to `results/<dataset>/<model>/<method>_infer.jsonl` and mirrored detailed histories to `*_detailed_history.jsonl` when available.

### 5. Sanity-check with debug mode
```bash
python inference.py --method_name vanilla --debug
```
The single-sample dry run prints the raw agent response plus token accounting so you can validate connectivity before full sweeps.

## ⚙️ Notable Flags
| Flag | Default | Description |
| --- | --- | --- |
| `--method_config_name` | `None` | Load method-specific YAML under `methods/<method>/configs/`.
| `--model_max_tokens` | `2048` | Upper bound for any single LLM completion.
| `--model_timeout` | `600` | Seconds to wait on API responses before triggering a retry.
| `--sequential` | `False` | Force single-threaded execution (e.g., for rate-limited endpoints).
| `--max_budget` | `10.0` | USD limit monitored by the cost manager (terminates the job on exceedance).
| `--require_val` | disabled | Enable validation pass for methods that support on-the-fly tuning.

## 📁 Repository Layout
- `methods/` — MAS abstractions (CoT, AutoGen, DyLAN, CAMEL, MACNet, MAV, etc.) unified through `methods/__init__.py`.
- `datasets/` — builders and cached JSON inputs for evaluation sets.
- `maas/utils/` — cost manager, token accounting helpers, placeholder async HTTP client.
- `history/` — example interaction logs; delete before production runs to avoid mixing outputs.
- `model_api_configs/` — endpoint registry consumed by `inference.py`.
- `utils/` — shared helpers such as `reserve_unprocessed_queries` and JSONL writers.


## Citation
```bibtex
@article{wan2025diagnose,
  title={Diagnose, Localize, Align: A Full-Stack Framework for Reliable LLM Multi-Agent Systems under Instruction Conflicts},
  author={Wan, Guancheng and Sun, Leixin and Dou, Longxu and Shi, Zitong and Wu, Fang and Jiang, Eric Hanchen and Huang, Wenke and Zhang, Guibin and Geng, Hejia and Tang, Xiangru and Yin, Zhenfei and Sun, Yizhou and Wang, Wei},
  journal={arXiv preprint arXiv:2509.23188},
  year={2025},
  url={https://arxiv.org/abs/2509.23188}
}
```

## 🤝 Contributing
Issues and pull requests are welcome. Please share reproducible configs and anonymize credentials when reporting bugs. For collaboration inquiries, feel free to open a GitHub discussion or contact the authors listed above.

## 🙏 Acknowledgements
We build on the MAS community’s open-source efforts, especially the [MASLab](https://github.com/MASWorks/MASLab) framework and the LlamaFactory ecosystem powering the DLA-SAIL training stack.
