# 购物 FAQ 客服 Demo

用 Streamlit 展示本地购物问答。BGE 先召回五条候选，交叉编码器重新排序。需要澄清时，网页展示两个完整问题，用户的点选会影响这两个候选下次展示的顺序。

## 运行

需要 Python 3.11 和 `curl`。首次运行下载约 1.23 GB 的模型文件。

### Linux

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python download_models.py
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download_models.py
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

打开 [本地网页](http://127.0.0.1:8501)。可以先问「我想找这单的快递单号，在哪个页面」，再问「弄电子票在哪个入口」。选中下载发票后，再问同一句即可观察排序变化。

## 目录与代码分工

| 位置 | 用途 |
|---|---|
| `app.py` | Streamlit 对话、澄清选项和反馈面板 |
| `faq/search.py` | TF-IDF 基线、BGE 召回、重排和应答判断 |
| `faq/feedback.py` | 点选后的排序更新和 SQLite 存储 |
| `faq/config.py` | 项目路径、模型版本和反馈更新参数 |
| `data/` | 店铺 FAQ、验证题、测试题、模拟点选与公开 FAQ 评测标注 |
| `download_models.py` | 下载 BGE 召回和重排模型 |
| `evaluate.py`、`plot_results.py` | 运行主实验、汇总指标并绘图 |
| `prepare_public_faq.py`、`compare_rerankers.py` | 转换公开 FAQ，比较 TF-IDF、BGE 召回与 BGE 加重排 |

`models/` 保存本地权重，`runtime/` 保存下载数据和反馈记录，`results/` 保存实验结果。主实验使用 30 条店铺 FAQ。验证集共 30 题，明确题、歧义题、库外题各 10 题。测试集共 55 题。

## 复现实验

以下命令中的 `python` 可以替换成 Linux 的 `.venv/bin/python` 或 Windows 的 `.\.venv\Scripts\python.exe`。

```text
python evaluate.py --device auto
python plot_results.py
```

公开 FAQ 补充实验先生成 30 条和 79 条两份知识库，再用同一套测试问法比较结果。

```text
python -m pip install opencc-python-reimplemented==0.1.7
python prepare_public_faq.py
python compare_rerankers.py --faq runtime/public-faq/faq.json --queries data/public_faq_eval.json --output results/public_faq
python compare_rerankers.py --faq runtime/public-faq/faq79.json --queries data/public_faq_eval.json --output results/public_faq/full_catalog
```

数据与模型来源见 [公开电商 FAQ](https://huggingface.co/datasets/dltdojo/ecommerce-faq-chatbot-dataset) 和 [BAAI BGE](https://huggingface.co/BAAI)。
