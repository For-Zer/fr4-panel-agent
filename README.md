# fr4-panel-agent

**主板 → FR4 前面板协同 Agent：看懂交互器件、遵守板厂工艺、感知器件高度，一键生成可直接打样的配套面板。**

读取嘉立创EDA专业版主板 `.eprj3` 工程，自动识别按键、LED、接插件、开关、旋钮、屏幕与定位孔，
结合嘉立创铣削工艺约束（内角圆角 ≥ 0.4 mm、最小槽宽 ≥ 0.8 mm）与器件高度，一键生成严丝合缝、
可直接打样的配套 FR4 前面板 `.eprj3`，并自动输出 **Gerber 叠图核验图**与**板色效果图**。

## 核心工程目标

1. **交互器件语义识别**：在真实板卡上稳定识别交互器件，并给出每种器件的开孔类型与公差。
2. **高精度工艺开孔与叠图核验**：面板开口中心与所服务器件的偏差 **≤ 0.05 mm**，DRC 0 错误，
   严格满足嘉立创铣刀内角圆角与最小槽宽约束。
3. **高度感知与结构配件推荐**：依据主板最高器件高度估算面板间距，输出建议铜柱长度。
4. **自然语言增量改版**：支持“CN1 开孔放大 0.2mm”“板色改为白板”“标题改成 555 呼吸灯”“面板留边改为 0mm”“去掉 D2 开孔”等结构化改版指令。

## 为什么这不是“简单复制坐标”

配套 FR4 面板在量产打样中必须同时处理真实的机电与工艺约束：

- **铣刀内角圆角与最小槽宽**：矩形开孔直接直角挖槽无法由圆形铣刀一次铣出，必须自动补齐内角圆角
  并校验最小槽宽；本工具用真实几何圆角（`buffer` 内缩再外扩）生成刀刃可走的圆弧，并统一通过
  `eda_core.geometry.check_panel_dfm` 校验。
- **正反面与器件归属**：面板只暴露**正面**交互器件；底面器件不能开孔，只参与间距计算。
- **器件归属与尺寸**：开孔尺寸由器件**自身焊盘跨度**推导，而不是猜测；因此先要正确把每个焊盘
  归属到其器件（嘉立创的焊盘表用“复合主键”，见下文）。
- **高度避让**：面板立在铜柱上，铜柱长度必须让最高的正面器件不被压迫。

## 实测结果（真实主板）

| 主板 | 器件 | 面板 | 开口 | 开口偏心（限 0.05 mm） | DRC | DFM | 丝印 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `呼吸灯板-555.eprj3`（100 × 64 mm） | 26 | 106 × 70 mm（零留边免费券版 `100 × 64 mm`） | 4（2 LED 导光孔 + 2 接插件圆角槽）+ 4 定位孔 | **最大 0.0002 mm**，4/4 落在器件上 | **PASS** | **0 error** | **0 碰撞** |
| `示例工程_快速入门.eprj2`（80 × 60 mm） | 33 | 86 × 66 mm | 12 器件 / **11 个开孔**（`P2+LED1` 薄隔筋 0.46→2.10 mm 自动合并为连通槽）+ 4 定位孔 | **最大 0.0006 mm**，12/12 落在器件上 | **PASS** | **0 error** | **0 碰撞** |

- **嘉立创官方平台实传验证**：自动导出的 `Panel_Gerber_555_100x64.zip`（零留边免费券尺寸）直接上传嘉立创 PCB 在线下单平台，**一次解析通过、2D 仿真图完整还原全部 4 处内槽/圆孔与角孔、自动报价**。
- **主板真实 NPTH 定位孔对齐**：若主板自带直径 ≥ 2.0 mm 定位孔/安装孔，面板自动对齐主板真实孔心；无定位孔时回退四角默认 M3 孔并在 `report.json` 标注 `pilot_source`。
- **相邻开孔薄隔筋自动保护**：`check_panel_dfm` 校验任意两开孔隔筋及开孔至板边留料（`< 0.8 mm` 报 error）；布局器自动将隔筋过薄的相邻开孔合并为可铣削的连通钥匙孔。

核验方式：开口中心取自**导出的面板 Gerber 回溯**（而不是生成器内存里的意图），与主板器件位置比对，
因此任何单位换算或坐标镜像的 bug 都会在这里暴露。建议铜柱长度：两块板均为 **8.0 mm**。

丝印同样按**产物级**核验：从导出的 Gerber 里回溯 `TOP_SILKSCREEN` 描边，逐一断言不越板框、
不与任何开口/定位孔相交。摆放阶段先用逐字宽度模型（在 `4.1.126` 上实测字形步进得到）预测包围盒，
构建后再读回编辑器自己算的 `getPrimitivesBBox` 做二次确认，两道都过才算 PASS。

## 快速开始

```powershell
python -m fr4_panel_agent build `
  --board C:/Users/Admin/Documents/LCEDA-Pro/projects/呼吸灯板-555/呼吸灯板-555.eprj3 `
  --out   output/555 `
  --color black

# 零留边（100×64 mm 免费券友好尺寸）与自然语言增量改版
python -m fr4_panel_agent build --board <eprj3> --out output/555_100x64 --margin 0 --color black
python -m fr4_panel_agent revise --report output/555/report.json --instruction "CN1 开孔放大 0.2mm" --out output/555_rev1
```

产物：

- `output/<name>/report.json` — 器件识别、开孔方案、DRC/DFM/偏心/丝印核验与验收结论；
- `output/<name>/overlay_check.png` — 主板 + 面板叠图核验（标题标注**本工具实测的开口偏心**与 DRC/DFM/丝印判定）；
- `output/<name>/panel_effect_black.png` / `panel_effect_white.png` — 嘉立创配色效果图
  （浅/深对比画布 + 外框与开孔浅色描边倒角，可直接发社区）；
- `output/<name>/Panel_Gerber.zip` — 从面板工程导出的 Gerber（含 NPTH 定位孔）；
- 面板 `.eprj3` 工程本身创建在编辑器工程根目录（默认
  `C:/Users/Admin/Documents/LCEDA-Pro/projects/<name>/`），可直接打开、改版、下单。
  工程名由主板名确定性推导（SHA-256 后缀），同一块主板重复 build 会**复用同一个工程目录**并整体重绘，
  不会在工程根目录里堆出多份近似副本。

**主板只读**：读取阶段只打开工程并读取画布数据，不会写入或改动原工程。

退出码：`0` = 全部验收项通过；`1` = 有验收项未通过；`2` = 输入/生成/核验异常。

## 关键实现事实（均已实机验证，非推测）

这些是从 `4.1.126` 上实测得到的、容易踩坑的 API 事实，代码与测试都围绕它们写成：

1. **PCB 画布坐标单位是 mil**，而 Gerber 与开源几何库用 mm；换算只在一处边界发生
   （`MIL_TO_MM = 0.0254`）。
2. **`TPCB_PolygonSourceArray` 用 SVG 坐标系（Y 向下）**，但 `R` 矩形模式的 `y` 是**上边沿**、
   高度朝 **−Y** 生长——这恰好与器件的笛卡尔坐标系一致，所以板框坐标可直接透传；该结论由
   “导出 Gerber 再读回”验证。
3. **焊盘归属靠复合主键**：器件自身列出的是**局部**焊盘 id，而焊盘表用
   `器件id + 局部id`（实测 `e0` + `e14` → `e0e14`）。
4. **`createProject` 不会把新工程设为当前工程**：必须先用 `open --path` 重新打开，才能
   `waitForReady` 并绘图；`dmt_Board.createBoard()` 实测会产出一块**重复板**，因此生成器改用
   `dmt_Pcb.createPcb()`，恰好一个 PCB。
5. **板框层上的多边形导出为“闭合描边环”（PolygonModel），不是 `G36` 区域**：因此必须**显式
   闭合环**（重复首点），否则导出缺一条边，`trace_closed_outlines` 无法成环。
6. **圆孔用 NPTH 焊盘**（`['ELLIPSE', d, d]` + `['ROUND', d]`、`metallization=false`）才会导出成
   真实钻孔；焊盘外形枚举里**没有 `CIRCLE`**。
7. **大块数据不能走 `--args`**（Windows 命令行约 32 KB 上限，真实主板 12 个开口就会超）：面板
   几何直接内联进 `--code-file` 的 JS 源码。

## 模块结构

| 模块 | 职责 |
| :--- | :--- |
| `extractor.py` | 通过 `EdaCliClient` 只读读取主板：板框、器件（封装/坐标/正反面）、焊盘与钻孔；统一换算为 mm |
| `classifier.py` | 规则识别交互器件（设计ator 前缀 + 权威封装名分层判定），分配开孔类型与公差，估算建议铜柱长度；可选 LLM **仅作建议** |
| `generator.py` | 调用 CLI 创建面板 `.eprj3`，在 `BOARD_OUTLINE` 画外框/圆角开孔槽、NPTH 定位孔，在 `TOP_SILKSCREEN` 写功能丝印（**逐标签防碰撞候选位**：下→上→右→左挑首个无碰撞位，并回读编辑器包围盒复核），跑 `PCB_Drc.check` 并导出 Gerber |
| `preview.py` | 从导出 Gerber 回溯开口并与器件比对（偏心 ≤ 0.05 mm）、回溯丝印做越界/压孔检查、`check_panel_dfm` 校验、叠图 PNG 与板色效果图（自绘，标题只报本工具实测指标） |
| `cli.py` | `python -m fr4_panel_agent build --board <eprj3> --out <dir> [--color black]` |

分类器为何“设计ator 优先级不是最高”：`LED0805` 封装就是 LED（该板把指示灯命名为 `D2`），而
`SMA_*` 是二极管封装、不是 RF 连接器；反过来 `CONN-TH_*` 是连接器（该板把 DC 座命名为 `U1`）。
分层顺序为：权威封装名 → 设计ator 前缀 → 通用封装 token → 无源器件字母。

## 共享底座接入

本项目复用 `eda-core`（本地同级目录 `../eda-core`）的以下能力，开发期为可编辑依赖：

| 用途 | 来源 |
| :--- | :--- |
| 主板 `.eprj3` 无头读取与会话管理 | `eda_core.cli.EdaCliClient` |
| 面板 Gerber 解析、闭合轮廓回溯 | `eda_core.geometry.parse_gerber` / `trace_closed_outlines` |
| 铣刀内角圆角与最小槽宽工艺校验 | `eda_core.geometry.check_panel_dfm` |
| 主板 + 面板叠图核验 | 复用 `eda_core.geometry` 的孔/多边形几何与 `configure_cjk_fonts`；叠图 PNG 由本仓库自绘，标题只报本工具验收指标 |
| 中文标题字体回退（消除方框） | `eda_core.geometry.configure_cjk_fonts` |

安装：

```powershell
cd e:\geminiworker\eda-core; python -m pip install -e ".[dev]"
cd e:\geminiworker\fr4-panel-agent; python -m pip install -e ".[dev]"
```

## 测试

```powershell
python -m pytest -m "not integration"   # 纯几何单元测试（无需编辑器）
python -m pytest                          # 含驱动真实编辑器的集成测试
```

## 开源协议

MIT License