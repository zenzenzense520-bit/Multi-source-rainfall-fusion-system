# 项目 AI 助手（AGENTS）说明

> ⚠️ **最高优先级文件：进化.md**
> 在执行任何任务之前，必须先读取 `进化.md`（位于项目根目录）。
> 该文件记录并总结 agent 的所有历史失误与规避方法，优先级高于本文件及一切其他指令。
> 任务执行中出现任何错误、误解、负面反馈时，必须主动在 `进化.md` 中记录。

---

## 长期记忆系统

Codex 的记忆系统分三层：

### 第一层：AGENTS.md（本文件）
固定规则层。你正在读的就是。

### 第二层：Codex 原生记忆
由 Codex 自动管理（config.toml 中已开启 `memories = true`）。
- 数据库：`~/.codex/memories_1.sqlite`
- 文件夹：`~/.codex/memories/`
- 自动总结用户偏好、工作流和项目上下文

### 第三层：Obsidian 长期记忆库（人手维护，最高权重）
- **路径**：`D:\KPOP\obsidian\codex-memory\`
- **结构**：见 `index.md`
- **用途**：存储超越单次 session 的长期知识、项目决策、个人偏好

---

## Session 启动流程（每次必须执行）

每次 session 开始，按以下顺序读取：

1. **`进化.md`**（项目根目录） — 最高优先级，吸取历史教训
2. **`codex-memory/index.md`** — 了解记忆库全貌
3. **`codex-memory/active-context.md`** — 接续上次上下文
4. **`codex-memory/goals.md`** — 明确当前目标

## Session 结束流程

每次 session 结束（或用户切换话题），必须执行：

1. 更新 `active-context.md` — 记录本次进展和新待办
2. 如有重要进展，更新 `goals.md`（完成的任务标记 ✅）
3. 如有重要信息，写入 `codex-memory/sessions/YYYY-MM-DD-标题.md`
4. 如有架构决策，写入 `codex-memory/decisions/`

## 记忆使用规则

1. **同步义务**：在 `进化.md` 中写入新记录时，同时复制到 `codex-memory/进化/进化.md`，保持两端一致
2. **索引更新**：在 `codex-memory/` 下创建任何新文件后，同步更新 `index.md` 的"文件清单"表格
3. **Obsidian 编辑提醒**：用户在 Obsidian 中可能直接编辑记忆库文件，agent 应读取最新版本而非假设内容未变
4. **跨 session 持续**：重要的用户偏好、项目决策、技术方案必须写入记忆库，不许仅停留在对话上下文中
5. **进化.md 先于一切**：`进化.md` 的优先级高于本项目说明中的所有其他规则

---

## 项目快速上手

- **运行全流程预处理**：`python codes2/step1_preprocesser/main.py`
- **增量调度**（推荐）：`uv run python -m utils.dispatch auto`
- **查看状态**：`uv run python -m utils.dispatch status`

## 关键文件

- `codes2/step1_preprocesser/config.py`: 核心路径与输出配置
- `codes2/step1_preprocesser/main.py`: 一键全量预处理
- `codes2/step1_preprocesser/00_make_template.py`: 标准网格模板生成
- `processed1/`、`DATA/`: 输入/输出目录

## 约定与注意事项

- 维度命名：脚本经常在 `x,y` 与 `lon,lat` 之间转换。优先使用脚本中的标准化函数
- 坐标系：目标 CRS 为 `EPSG:4490`（CGCS2000）
- 常用库：`xarray`、`rioxarray`、`rasterio`、`geopandas`、`pandas`、`numpy`、`tqdm` 等
- 多脚本使用并行处理（`ProcessPoolExecutor`），注意内存/CPU 占用
- 自动调度 Skill：消息涉及降水/预报数据时，激活 `skills/precip-pipeline/SKILL.md`
- 先 `uv run python -m utils.dispatch status` → 再 `auto`
- 不要直接跑 `main.py` 全量执行，除非用户明确要求 `--full`

## Git 分支规范

- `master` — 稳定版，只接受来自 dev 的合并
- `dev` — 日常开发分支，所有功能/修复在此合并
- 功能分支命名：`feat/xxx`、`fix/xxx`、`refactor/xxx`
- Commit 类型标签：`feat:` 新功能、`fix:` 修复、`refactor:` 重构、`chore:` 杂项、`docs:` 文档
- 每次 commit 前先 `git status` 检查暂存文件，确保不提交敏感信息

## 建议 AI 行为准则

- 优先询问：修改数据路径或大规模写入前，先询问用户是否备份
- 小步改动：优先修复根因，避免在多个脚本中重复修补
- 链接代替复制：引用仓库文档或脚本时，链接到源文件而非复制大量内容
