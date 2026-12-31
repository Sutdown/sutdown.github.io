/* 模型评测看板 —— 数据快照
   AA = Artificial Analysis Intelligence Index v5.0.2（11/28 快照，逐个对照 AA 模型页核对）
   Arena = LMArena 文本竞技场（11/22 快照，302 个型号，Bradley-Terry + style control）
   $/任务 = 同口径单任务成本；空值代表该来源未给出，不做推测
   收录口径：AA 前十 + Arena 前十 全覆盖，再按能力/成本补若干有代表性的型号
   页面展示的「数据刷新时间」在 content/page/model/index.md 的 dataUpdated 字段 */

interface Model {
  id: string;
  name: string;
  short: string;
  vendor: string;
  region: "overseas" | "cn";
  cost: number | null;
  aa: number | null;
  arena: number | null;
  desc: string;
  buy: string;
  tag?: string;
  tagType?: string;
  /* 榜单名次：只记两个榜单前十的名次，用来在点选详情里写「AA 第 1 · Arena 第 3」
     图上和表里都不再单独打「前十」标记，名次收进 hover / 详情 */
  aaRank?: number;
  arRank?: number;
  /* 能力特点：只取厂商发布说明里明示的能力项、站内评测里可核对的基准
     （Terminal-Bench / CursorBench / FrontierCode / AA-Briefcase）、
     以及型号档位本身（Flash→低延迟、开放权重）。不按「分高就什么都标」推。 */
  traits?: string[];
}

const P = {
  anthropic: "https://www.anthropic.com/pricing",
  openai: "https://openai.com/api/pricing/",
  google: "https://ai.google.dev/gemini-api/docs/pricing",
  meta: "https://www.meta.ai/",
  xai: "https://x.ai/api",
  deepseek: "https://api-docs.deepseek.com/quick_start/pricing",
  kimi: "https://platform.moonshot.cn/docs/pricing",
  qwen: "https://help.aliyun.com/zh/model-studio/models",
  glm: "https://open.bigmodel.cn/pricing",
  hy: "https://cloud.tencent.com/product/hunyuan",
  baidu: "https://cloud.baidu.com/product/wenxinworkshop",
};

const MODELS: Model[] = [
  { id: "fable52", name: "Claude Fable 5.2", short: "Fable 5.2", vendor: "Anthropic", region: "overseas",
    cost: 26.54, aa: 65, arena: 1477, aaRank: 1, buy: P.anthropic, tag: "能力上限", tagType: "hot",
    traits: ["long", "reason", "agent"],
    desc: "AA 榜首；Arena 文本榜第 27，静态最强与短期对话偏好不是同一件事。" },
  { id: "neon4", name: "Gemini 4 Neon", short: "Neon 4", vendor: "Google", region: "overseas",
    cost: 6.44, aa: 62, arena: 1523, aaRank: 2, arRank: 3, buy: P.google,
    traits: ["long", "reason", "multi"],
    desc: "62 分档里 Arena 最高（第 3）；成本约 Opus 5.5 的六成。" },
  { id: "astra62", name: "GPT-6.2 Astra", short: "Astra 6.2", vendor: "OpenAI", region: "overseas",
    cost: 4.00, aa: 62, arena: 1413, aaRank: 2, buy: P.openai, tag: "质量优先", tagType: "hot",
    traits: ["reason", "code", "multi"],
    desc: "与 Neon 同为 62 分但便宜 38%；Arena 只有 1413（第 112），短对话偏好远低于静态分。" },
  { id: "carbon4", name: "Gemini 4 Carbon", short: "Carbon 4", vendor: "Google", region: "overseas",
    cost: 7.76, aa: 60, arena: 1539, aaRank: 4, arRank: 1, buy: P.google, tag: "受限发布", tagType: "hot",
    traits: ["reason", "code", "long"],
    desc: "Arena 文本榜第一，但仅向网络安全防御方开放，投票者多为调不到它的人。" },
  { id: "opus55", name: "Claude Opus 5.5", short: "Opus 5.5", vendor: "Anthropic", region: "overseas",
    cost: 10.04, aa: 59, arena: 1514, aaRank: 5, arRank: 4, buy: P.anthropic,
    traits: ["code", "agent", "reason"],
    desc: "Terminal-Bench 4.0 达 66.4%、Agent 榜第一；发布页主动列出两处落后项。" },
  { id: "gpt6astra", name: "GPT-6 Astra", short: "Astra 6", vendor: "OpenAI", region: "overseas",
    cost: 6.24, aa: 57, arena: 1441, aaRank: 6, buy: P.openai, tag: "上一代", tagType: "cut",
    traits: ["reason", "multi", "long"],
    desc: "被 6.2 接替的旗舰；同为 57 分，却比 Sol 6.2 贵 5 倍。" },
  { id: "sol62", name: "GPT-6.2 Sol", short: "Sol 6.2", vendor: "OpenAI", region: "overseas",
    cost: 1.01, aa: 57, arena: 1414, aaRank: 6, buy: P.openai, tag: "性价比", tagType: "cut",
    traits: ["reason", "cheap"],
    desc: "57 分档位中成本最低，约为同分 Sonnet 的十分之一。" },
  { id: "sonnet55", name: "Claude Sonnet 5.5", short: "Sonnet 5.5", vendor: "Anthropic", region: "overseas",
    cost: 10.02, aa: 55, arena: 1469, aaRank: 8, buy: P.anthropic,
    traits: ["code", "agent", "long"],
    desc: "指数比 Opus 5.5 低 4 分，单任务成本 $10.02 与 Opus 的 $10.04 几乎相同。" },
  { id: "sol61", name: "GPT-6.1 Sol", short: "Sol 6.1", vendor: "OpenAI", region: "overseas",
    cost: 1.27, aa: 55, arena: 1446, aaRank: 8, buy: P.openai,
    traits: ["reason", "cheap"],
    desc: "与 Sonnet 5.5 同分，价格是它的八分之一；但新一代 Sol 6.2 又多 2 分且更便宜。" },
  { id: "hydrogen4", name: "Gemini 4 Hydrogen", short: "Hydrogen 4", vendor: "Google", region: "overseas",
    cost: 3.16, aa: 54, arena: 1502, aaRank: 10, arRank: 8, buy: P.google,
    traits: ["long", "multi"],
    desc: "Gemini 4 系列中档位；54 分 / $3.16，卡在 Astra 与 Sol 之间。" },
  { id: "argon4", name: "Gemini 4 Argon", short: "Argon 4", vendor: "Google", region: "overseas",
    cost: 7.06, aa: 51, arena: 1528, arRank: 2, buy: P.google,
    traits: ["long", "multi"],
    desc: "Arena 第 2、票数最多；却同时落后于 57 分 / $1.01 的 Sol。" },
  { id: "terra61", name: "GPT-6.1 Terra", short: "Terra 6.1", vendor: "OpenAI", region: "overseas",
    cost: 0.96, aa: 51, arena: 1426, buy: P.openai,
    traits: ["cheap", "reason"],
    desc: "$1 以下能力最高的型号；比 Sol 6.2 少 6 分，省下的钱不明显。" },
  { id: "kimi31", name: "Kimi K3.1 Pro", short: "Kimi K3.1", vendor: "Moonshot Kimi", region: "cn",
    cost: 3.68, aa: 47, arena: 1459, buy: P.kimi, tag: "开放权重", tagType: "cut",
    traits: ["code", "agent", "cn"],
    desc: "开放权重能力上限，Terminal-Bench 4.0 达 67%，编码接近 Opus 5.5。" },
  { id: "fable51", name: "Claude Fable 5.1", short: "Fable 5.1", vendor: "Anthropic", region: "overseas",
    cost: 12.99, aa: 49, arena: 1512, arRank: 5, buy: P.anthropic, tag: "上一代", tagType: "cut",
    traits: ["long", "reason", "agent"],
    desc: "标价 $10/$50 的上代旗舰；Arena 仍有 1512（第 5），但 AA 49 分、$12.99 的单任务成本被同门 Opus 5.5（59 分 / $10.04）双面盖过。" },
  { id: "museWonder", name: "Muse Wonder", short: "Muse Wonder", vendor: "Meta", region: "overseas",
    cost: 6.95, aa: 44, arena: 1504, arRank: 7, buy: P.meta,
    traits: ["long", "multi", "agent"],
    desc: "Meta 首代闭源旗舰；同样 $7 上下，Astra 6.2 得 62 分、它得 44 分。" },
  { id: "opus5", name: "Claude Opus 5", short: "Opus 5", vendor: "Anthropic", region: "overseas",
    cost: 11.82, aa: 44, arena: 1506, arRank: 6, buy: P.anthropic,
    traits: ["reason", "code", "long"],
    desc: "44 分却要 $11.82：比分更低的 Sol 6.2 贵 11 倍；Arena 却有 1506（第 6），又是人偏好与静态分脱节的一例。" },
  { id: "opus46", name: "Claude Opus 4.6", short: "Opus 4.6", vendor: "Anthropic", region: "overseas",
    cost: null, aa: null, arena: 1502, arRank: 9, buy: P.anthropic, tag: "无成本档案", tagType: "cut",
    traits: ["reason", "long", "code"],
    desc: "2026-02 的旧旗舰，Arena 仍守住 1502（第 9）。AA 自 v5 起不再给这个型号综合分与任务成本，两个坐标都缺，因此只能进列表、进不了散点图。" },
  { id: "qwen4", name: "Qwen4 Max", short: "Qwen4 Max", vendor: "阿里 Qwen", region: "cn",
    cost: 3.27, aa: 43, arena: null, buy: P.qwen,
    traits: ["long", "cn", "reason"],
    desc: "知识工作强，AA-Briefcase 1686 Elo；闭源模型。" },
  { id: "haiku55", name: "Claude Haiku 5.5", short: "Haiku 5.5", vendor: "Anthropic", region: "overseas",
    cost: 0.41, aa: 37, arena: 1398, buy: P.anthropic,
    traits: ["code", "fast", "cheap"],
    desc: "CursorBench 从 max 降到 high 只丢 1.8 分却省 70%。" },
  { id: "museEmber", name: "Muse Ember", short: "Muse Ember", vendor: "Meta", region: "overseas",
    cost: 0.14, aa: 36, arena: null, buy: P.meta, tag: "最低价", tagType: "cut",
    traits: ["cheap", "fast", "agent"],
    desc: "36 分只要 $0.14，与 37 分的 Haiku 5.5 同档却便宜六成六。" },
  { id: "hy4", name: "腾讯 Hy4", short: "Hy4", vendor: "腾讯混元", region: "cn",
    cost: 1.03, aa: 35, arena: null, buy: P.hy,
    traits: ["code", "cn"],
    desc: "综合分最低，FrontierCode 为国内最高。" },
  { id: "grok47", name: "Grok 4.7", short: "Grok 4.7", vendor: "xAI", region: "overseas",
    cost: 6.18, aa: 35, arena: 1401, buy: P.xai,
    traits: ["multi"],
    desc: "xAI 当前最高档；$6.18 换 35 分，Arena 也只在 1401（第 127）。" },
  { id: "ds41", name: "DeepSeek V4.1 Flash", short: "DS V4.1", vendor: "DeepSeek", region: "cn",
    cost: 0.60, aa: 33, arena: 1463, buy: P.deepseek, tag: "低成本", tagType: "cut",
    traits: ["cheap", "cn"],
    desc: "单位成本最低的通用档，1017 更新补上部分短板；长程终端任务仍弱。" },
  { id: "glm53", name: "GLM-5.3", short: "GLM-5.3", vendor: "智谱 GLM", region: "cn",
    cost: 5.01, aa: 32, arena: 1475, buy: P.glm,
    traits: ["code", "cn", "agent"],
    desc: "比 33 分的 DeepSeek V4.1 Flash 贵 8 倍。" },
  { id: "gflash38", name: "Gemini 3.8 Flash", short: "Gemini 3.8F", vendor: "Google", region: "overseas",
    cost: 3.02, aa: 31, arena: 1501, arRank: 10, buy: P.google, tag: "旧尺高分", tagType: "cut",
    traits: ["fast", "multi", "long"],
    desc: "发布时报 59 分，10/27 指数重设后重测只有 31，两套尺子不可比；Arena 倒是稳在 1501（第 10），$3.02 也不便宜。" },
  { id: "ernie55", name: "ERNIE 5.5 Flash Preview", short: "ERNIE 5.5F", vendor: "百度", region: "cn",
    cost: 1.14, aa: 31, arena: null, buy: P.baidu,
    traits: ["fast", "cn", "cheap"],
    desc: "千帆上的 Flash 预览档；同价位 Terra 6.1 得 51 分，差 20 分。" },
  { id: "luna6", name: "GPT-6 Luna", short: "Luna 6", vendor: "OpenAI", region: "overseas",
    cost: 0.15, aa: 28, arena: 1391, buy: P.openai, tag: "低价入口", tagType: "cut",
    traits: ["cheap", "fast"],
    desc: "能力前沿的低价入口，28 分 / $0.15；被 36 分 / $0.14 的 Ember 支配。" },
];

type Mode = "aa" | "arena";
const $ = (id: string): HTMLElement => document.getElementById(id) as HTMLElement;
const esc = (s: string): string => String(s).replace(/[&<>"]/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c] as string));
const costText = (v: number | null): string => v === null ? "—" : "$" + v.toFixed(2);
const modeName = (m: Mode): string => m === "aa" ? "AA" : "Arena";

let chartMode: Mode = "aa";
let activeSeries = "全部";
let keyword = "";
let sortBy = "costAsc";
let onlyScore = false;
let selectedId: string | null = null;

const seriesList = ["全部", "Anthropic", "OpenAI", "Google", "Meta", "xAI", "国内模型"];

/* 特点词表：key 存数据，label 上屏。顺序按「谁会真的拿它当筛选条件」排 */
const TRAITS: { key: string; label: string; short: string }[] = [
  { key: "long", label: "长上下文", short: "长文" },
  { key: "reason", label: "深度推理", short: "推理" },
  { key: "code", label: "代码工程", short: "代码" },
  { key: "agent", label: "智能体", short: "智能体" },
  { key: "multi", label: "多模态", short: "多模态" },
  { key: "cn", label: "中文语境", short: "中文" },
  { key: "cheap", label: "低价", short: "低价" },
  { key: "fast", label: "低延迟", short: "低延迟" },
];
const T_LABEL: Record<string, string> = Object.fromEntries(TRAITS.map((t) => [t.key, t.label]));
const T_SHORT: Record<string, string> = Object.fromEntries(TRAITS.map((t) => [t.key, t.short]));
let activeTraits: string[] = [];

/* ---------- 几何 ---------- */
/* 坐标系跟着容器实际像素走。早先 viewBox 固定 900×540，配合 preserveAspectRatio="meet"，
   容器被拉高（全屏、右侧表格变长）时 SVG 会等比居中，图上下就空出两条白带。 */
let G = { L: 84, R: 868, T: 30, B: 474 };
function fitPlot(): void {
  const plot = document.getElementById("me-plot");
  const svg = document.getElementById("me-scatter") as unknown as SVGSVGElement | null;
  if (!plot || !svg) return;
  const w = Math.round(plot.clientWidth), h = Math.round(plot.clientHeight);
  if (!w || !h) return;
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  svg.setAttribute("preserveAspectRatio", "none");
  /* 左留纵轴标签、右留 22 给末端标签，底留 50：一行刻度 + 一行轴注，够用不浪费 */
  G = { L: w < 620 ? 64 : 76, R: w - 22, T: 22, B: h - 50 };
}
const X_MIN = 0.1, X_MAX = 40;
const lg = (v: number): number => Math.log(v / X_MIN) / Math.log(X_MAX / X_MIN);
const PX = (v: number): number => G.L + lg(v) * (G.R - G.L);
const yCfg: Record<Mode, { min: number; max: number; ticks: number[] }> = {
  aa: { min: 24, max: 68, ticks: [25, 30, 35, 40, 45, 50, 55, 60, 65] },
  arena: { min: 1372, max: 1548, ticks: [1380, 1400, 1420, 1440, 1460, 1480, 1500, 1520, 1540] },
};
const PY = (v: number, m: Mode): number => {
  const c = yCfg[m];
  return G.B - ((v - c.min) / (c.max - c.min)) * (G.B - G.T);
};
const xTicks = [0.1, 0.2, 0.3, 0.5, 1, 2, 3, 5, 10, 20, 30];
const ACC: Record<Mode, string> = { aa: "#c78d9b", arena: "#7ba78a" };

interface Pt { id: string; name: string; val: number; x: number; y: number; }

function ptsFor(mode: Mode): Pt[] {
  return MODELS.filter((m) => passFilter(m) && m.cost !== null && m[mode] !== null)
    .map((m) => ({ id: m.id, name: m.short, val: m[mode] as number, x: m.cost as number, y: m[mode] as number }));
}

function overlap(a: any, b: any): number {
  const w = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);
  const h = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
  return w > 0 && h > 0 ? w * h : 0;
}

/* 标签排布：环形候选位 + 冲突代价，密集处用锚点保证可读 */
const OFF: Record<Mode, Record<string, number[]>> = {
  aa: {
    luna6: [12, 20, "start"], haiku55: [12, -30, "start"], ds41: [-12, 24, "end"],
    sol62: [14, -34, "start"], hy4: [14, 20, "start"], qwen4: [12, -32, "start"],
    kimi31: [14, 20, "start"], astra62: [-14, -34, "end"], glm53: [12, 26, "start"],
    argon4: [14, 20, "start"], opus55: [-14, -36, "end"], fable52: [0, 20, "middle"],
    /* 上半区密集段：四个新点朝空白侧铺开，避免压在帕累托线上 */
    neon4: [10, -42, "start"], carbon4: [14, 25, "start"],
    gpt6astra: [-15, 23, "end"], terra61: [-16, 22, "end"],
    sonnet55: [14, 22, "start"], museWonder: [16, -42, "start"],
    grok47: [14, 20, "start"], museEmber: [-14, -30, "end"], ernie55: [-12, 26, "end"],
    /* 新补的三个可画点 */
    fable51: [14, 22, "start"], opus5: [-14, 28, "end"], gflash38: [-14, 22, "end"],
  },
  arena: {
    argon4: [-16, -30, "end"], opus55: [-16, -36, "end"], fable52: [-14, -26, "end"],
    /* Arena 上半区 1500–1515 挤了 5 个点，朝四个方向摊开 */
    fable51: [16, -40, "start"], opus5: [16, 22, "start"], neon4: [14, 26, "start"],
    gflash38: [-14, 20, "end"], hydrogen4: [-14, -30, "end"], carbon4: [14, -16, "start"],
    museWonder: [0, 20, "middle"],
  },
};
function boxOf(tx: number, ty: number, w: number, h: number, anchor: string): any {
  return { x: anchor === "start" ? tx : anchor === "end" ? tx - w : tx - w / 2, y: ty, w, h };
}
function layoutLabels(pts: Pt[], mode: Mode): any[] {
  const items = pts.map((p) => ({ ...p, sx: PX(p.x), sy: PY(p.y, mode) }));
  const order = items.slice().sort((a, b) => a.sx - b.sx || b.sy - a.sy);
  const boxes: any[] = [], res: any[] = [];
  const R = 8.5;
  const cands = [
    [14, -6, "start"], [14, 21, "start"], [14, -33, "start"], [14, 48, "start"],
    [-14, -6, "end"], [-14, 21, "end"], [-14, -33, "end"], [-14, 48, "end"],
    [0, -18, "middle"], [0, 33, "middle"], [15, -60, "start"], [0, 62, "middle"],
  ];
  order.forEach((p) => {
    const w = Math.max(p.name.length * 5.9, (costText(p.x) + "  ·  " + p.val).length * 5.0) + 7;
    const h = 26;
    const pack = (tx: number, ty: number, anchor: string, r: any) => ({ r, tx, ty, anchor, dx: tx - p.sx, dy: ty - p.sy });
    const fixed = (OFF[mode] || {})[p.id];
    const list: number[][] = fixed
      ? [[fixed[0], fixed[1], fixed[2], 1], ...cands.map((c) => [...c, 0])]
      : cands.map((c) => [...c, 0]);
    let best: any = null;
    list.forEach(([dx, dy, anchor, pref]) => {
      const tx = p.sx + dx, ty = p.sy + dy;
      const r = boxOf(tx, ty, w, h, anchor as string);
      let cost = Math.hypot(dx, dy) * 0.5 - pref * 70;
      if (r.x < G.L - 6 || r.x + r.w > G.R + 6 || r.y < G.T - 4 || r.y + r.h > G.B + 4) cost += 5e5;
      boxes.forEach((q) => { cost += 260 * overlap(r, q); });
      /* 自身点也要避让（权重低一档，允许靠近但不许盖住）：
         原来 only `o !== p`，标签会落在自己点的正上方把圆点压掉 */
      items.forEach((o) => {
        const wgt = o === p ? 130 : 190;
        cost += wgt * overlap(r, { x: o.sx - R, y: o.sy - R, w: R * 2, h: R * 2 });
      });
      if (!best || cost < best.cost) best = { cost, packed: pack(tx, ty, anchor as string, r) };
    });
    // 窄屏保留所有数据点，用点选查看放不下的标签。
    if (G.R - G.L < 450 && best.cost > 200) return;
    boxes.push(best.packed.r);
    res.push({ p, best: best.packed });
  });
  return res;
}

function drawChart(): void {
  fitPlot();
  const svg = document.getElementById("me-scatter") as unknown as SVGSVGElement;
  const mode = chartMode, accent = ACC[mode];
  const pts = ptsFor(mode);
  const c = yCfg[mode];
  let s = "";

  c.ticks.forEach((t) => {
    const y = PY(t, mode);
    s += `<line x1="${G.L}" y1="${y.toFixed(1)}" x2="${G.R}" y2="${y.toFixed(1)}" stroke="#00000010" stroke-width="1"/>`;
    s += `<text x="${G.L - 14}" y="${(y + 3.6).toFixed(1)}" text-anchor="end" font-size="10.5" font-family="monospace" fill="#9a9287">${t}</text>`;
  });
  const ticks = G.R - G.L < 350 ? [0.1, 0.3, 1, 3, 10, 30] : xTicks;
  ticks.forEach((t) => {
    const x = PX(t);
    s += `<line x1="${x.toFixed(1)}" y1="${G.T}" x2="${x.toFixed(1)}" y2="${G.B}" stroke="#00000008" stroke-width="1"/>`;
    s += `<text x="${x.toFixed(1)}" y="${G.B + 19}" text-anchor="middle" font-size="10.5" font-family="monospace" fill="#9a9287">$${t}</text>`;
  });
  s += `<line x1="${G.L}" y1="${G.B}" x2="${G.R}" y2="${G.B}" stroke="#a0907d55" stroke-width="1"/>`;
  s += `<text x="${G.L}" y="${G.B + 39}" font-size="10" fill="#9a9287" letter-spacing=".06em">单任务成本 USD（越低越便宜）→</text>`;
  s += `<text x="${G.R}" y="${G.B + 39}" text-anchor="end" font-size="10" fill="#b2a89c" font-family="monospace">log scale</text>`;
  s += `<text x="26" y="${G.T}" font-size="10" fill="#9a9287" letter-spacing=".08em">${mode === "aa" ? "AA 指数" : "Arena 分"}</text>`;

  const front: Pt[] = [];
  let best = -Infinity;
  pts.slice().sort((a, b) => a.x - b.x || b.y - a.y).forEach((p) => {
    if (p.y > best + 0.001) { best = p.y; front.push(p); }
  });
  const fpts = front.map((p) => PX(p.x).toFixed(1) + "," + PY(p.y, mode).toFixed(1)).join(" ");
  s += `<defs><linearGradient id="me-grad" x1="0" y1="1" x2="1" y2="0">
          <stop offset="0" stop-color="${accent}" stop-opacity=".35"/>
          <stop offset="1" stop-color="${accent}" stop-opacity="1"/>
        </linearGradient></defs>`;
  if (front.length > 1)
    s += `<polyline points="${fpts}" fill="none" stroke="url(#me-grad)" stroke-width="2.2" stroke-linecap="round" opacity=".9"/>`;

  /* 名次只留在「点选后的详情条」里；图上不再给前十套细环——那圈环在密集成片的地方
     只是噪音，还让圆点看着一大一小 */
  pts.forEach((p) => {
    const x = PX(p.x).toFixed(1), y = PY(p.y, mode).toFixed(1);
    const onF = front.includes(p), col = onF ? accent : "#b9b1a4";
    if (onF) s += `<circle cx="${x}" cy="${y}" r="16" fill="${accent}" opacity=".1"/>`;
    s += `<circle class="me-dot" data-id="${p.id}" cx="${x}" cy="${y}" r="${onF ? 7.4 : 5.8}"
           fill="${col}" stroke="var(--me-bg)" stroke-width="${onF ? 2.4 : 1.8}"/>`;
  });

  const placed = layoutLabels(pts, mode);
  const lines: string[] = [], texts: string[] = [];
  placed.forEach(({ p, best: bp }) => {
    const { tx, ty, anchor, r } = bp;
    texts.push(`<text class="me-ln" x="${tx}" y="${ty + 11}" text-anchor="${anchor}" font-size="10.5" font-weight="600" fill="currentColor">${esc(p.name)}</text>`);
    texts.push(`<text class="me-ls" x="${tx}" y="${ty + 22.5}" text-anchor="${anchor}" font-size="9.2" font-family="monospace" fill="#9a9287">${costText(p.x)} · ${p.val}</text>`);
    /* 引线端点推到文字框外 6px，避免贴着字头看着像压字 */
    const ex = Math.min(Math.max(p.sx, r.x - 6), r.x + r.w + 6);
    const ey = Math.min(Math.max(p.sy, r.y - 6), r.y + r.h + 6);
    if (Math.hypot(ex - p.sx, ey - p.sy) > 6) {
      lines.push(`<path d="M${p.sx.toFixed(1)},${p.sy.toFixed(1)} L${ex.toFixed(1)},${ey.toFixed(1)}" stroke="#b9b1a4" stroke-width="1" fill="none"/>`);
      lines.push(`<circle cx="${ex.toFixed(1)}" cy="${ey.toFixed(1)}" r="1.7" fill="#b9b1a4"/>`);
    }
  });
  if (!pts.length)
    s += `<text x="${(G.L + G.R) / 2}" y="${(G.T + G.B) / 2}" text-anchor="middle" font-size="12" fill="#b2a89c">当前筛选下没有可画的模型（该榜无分或缺成本档案）</text>`;
  svg.innerHTML = s + lines.join("") + texts.join("");

  $("me-legend").innerHTML = `
    <span style="color:${accent}"><i style="background:${accent}"></i>帕累托前沿</span>
    <span><i style="background:#b9b1a4"></i>被支配</span>
    <span class="ft">${pts.length} 个可画点${front.length ? " · " + front.map((p) => costText(p.x) + "/" + p.val).join(" → ") : ""}</span>`;

  renderRecs(mode);

  svg.querySelectorAll(".me-dot").forEach((el) => {
    const id = (el as HTMLElement).dataset.id as string;
    const p = pts.find((q) => q.id === id) as Pt;
    el.addEventListener("click", () => selectModel(id));
    el.addEventListener("mouseenter", (e) => { el.setAttribute("r", front.includes(p) ? "9.4" : "7.4"); showTip(e, p); });
    el.addEventListener("mousemove", (e) => showTip(e, p));
    el.addEventListener("mouseleave", () => { el.setAttribute("r", front.includes(p) ? "7.4" : "5.8"); $("me-tip").classList.remove("on"); });
  });
  if (selectedId) markSelected(selectedId);
}

const REC_KIND: Record<string, { label: string; color: string; why: string }> = {
  best: { label: "最强性能", color: "", why: "当前指标下分数最高" },
  value: { label: "性价比", color: "#7ba78a", why: "每美元换到的能力最多" },
  sweet: { label: "均衡之选", color: "#b08948", why: "价格与能力都不极端的那个点" },
  step: { label: "进阶之选", color: "#9a9287", why: "比最低价档贵一档，分数明显上台阶" },
};
function renderRecs(mode: Mode): void {
  const box = $("me-recs");
  const pts = ptsFor(mode).slice();
  if (!pts.length) { box.innerHTML = ""; return; }
  const maxS = Math.max(...pts.map((p) => p.y)), minS = Math.min(...pts.map((p) => p.y));
  const maxR = Math.max(...pts.map((p) => p.x)), minR = Math.min(...pts.map((p) => p.x));
  const norm = (p: Pt): number => (p.y - minS) / ((maxS - minS) || 1);
  /* 被支配 = 存在更便宜且不更弱的点；推荐位不该落在这种点上 */
  const dominated = (p: Pt): boolean =>
    pts.some((q) => q.id !== p.id && q.x <= p.x && q.y >= p.y && (q.x < p.x || q.y > p.y));
  const used = new Set<string>(), out: { p: Pt; kind: string }[] = [];
  const take = (cmp: (a: Pt, b: Pt) => number, kind: string, keep?: (p: Pt) => boolean): void => {
    const c = pts.filter((p) => !used.has(p.id) && (!keep || keep(p))).sort(cmp)[0];
    if (c) { used.add(c.id); out.push({ p: c, kind }); }
  };
  take((a, b) => b.y - a.y || a.x - b.x, "best");
  take((a, b) => (norm(b) / b.x) - (norm(a) / a.x), "value", (p) => !dominated(p));
  take((a, b) => ((a.x / maxR) ** 2 + (1 - norm(a)) ** 2) - ((b.x / maxR) ** 2 + (1 - norm(b)) ** 2), "sweet", (p) => !dominated(p));
  take((a, b) => a.x - b.x || b.y - a.y, "step", (p) => p.x > minR + 1e-9 && !dominated(p));

  box.innerHTML = out.map(({ p, kind }) => {
    const m = MODELS.find((x) => x.id === p.id) as Model, k = REC_KIND[kind];
    const color = k.color || ACC[mode];
    return `<button class="me-rec" data-id="${m.id}" style="--rc:${color}" title="${esc(k.why)}｜${esc(m.desc)}">
        <span class="me-rec-tag"><i></i>${k.label}</span>
        <span class="me-rec-name">${esc(m.short)}</span>
        <span class="me-rec-meta">${costText(m.cost)} · ${modeName(mode)} ${p.y}</span>
      </button>`;
  }).join("");
  box.querySelectorAll(".me-rec").forEach((b) => {
    (b as HTMLElement).onclick = () => selectModel((b as HTMLElement).dataset.id as string);
  });
  syncRecSel();
}
function syncRecSel(): void {
  document.querySelectorAll("#me-recs .me-rec").forEach((b) =>
    b.classList.toggle("sel", (b as HTMLElement).dataset.id === selectedId));
}

function showTip(e: MouseEvent, p: Pt): void {
  const m = MODELS.find((x) => x.id === p.id) as Model;
  const box = $("me-plot").getBoundingClientRect();
  const tip = $("me-tip");
  tip.innerHTML = `<b>${esc(m.name)}</b>
    <div class="row">${costText(m.cost)}  ·  AA ${m.aa ?? "—"}  ·  Arena ${m.arena ?? "—"}</div>
    ${(m.traits || []).length ? `<div class="tr">${m.traits.map((t) => esc(T_LABEL[t] || t)).join(" · ")}</div>` : ""}
    ${m.tag ? `<div style="margin-top:2px;color:#b2a89c">${esc(m.tag)}</div>` : ""}`;
  tip.classList.add("on");
  let x = e.clientX - box.left + 16, y = e.clientY - box.top - 12;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  if (x + w > box.width) x = e.clientX - box.left - w - 16;
  if (y + h > box.height) y = box.height - h - 4;
  if (y < 0) y = 0;
  tip.style.left = x + "px"; tip.style.top = y + "px";
}

/* ---------- 列表 ---------- */
function renderChips(): void {
  $("me-chips").innerHTML = seriesList.map((s) =>
    `<button class="me-chip ${s === activeSeries ? "on" : ""}" data-s="${esc(s)}">${esc(s)}</button>`).join("");
  $("me-chips").querySelectorAll(".me-chip").forEach((b) => {
    (b as HTMLElement).onclick = () => {
      activeSeries = (b as HTMLElement).dataset.s as string;
      renderChips(); renderTraits(); renderAll();
    };
  });
}
function inTraits(m: Model): boolean {
  if (!activeTraits.length) return true;
  const own = m.traits || [];
  return activeTraits.every((t) => own.includes(t));
}
function inSeries(m: Model): boolean {
  if (activeSeries === "全部") return true;
  if (activeSeries === "国内模型") return m.region === "cn";
  return m.vendor === activeSeries;
}
function inQuery(m: Model): boolean {
  return !keyword || (m.name + " " + m.vendor + " " + m.short).toLowerCase().includes(keyword.toLowerCase());
}
/* 图与表共用同一套筛选条件，筛选后散点与帕累托前沿一起重算 */
function passFilter(m: Model): boolean {
  return inSeries(m) && inQuery(m) && inTraits(m) && (!onlyScore || m.arena !== null);
}
function getFiltered(): Model[] {
  const list = MODELS.filter(passFilter);
  const cmp: Record<string, (a: Model, b: Model) => number> = {
    costAsc: (a, b) => (a.cost ?? 1e9) - (b.cost ?? 1e9) || a.name.localeCompare(b.name),
    costDesc: (a, b) => (b.cost ?? -1) - (a.cost ?? -1) || a.name.localeCompare(b.name),
    aaDesc: (a, b) => (b.aa ?? -1) - (a.aa ?? -1) || (a.cost ?? 1e9) - (b.cost ?? 1e9),
    arenaDesc: (a, b) => (b.arena ?? -1) - (a.arena ?? -1) || (a.cost ?? 1e9) - (b.cost ?? 1e9),
    nameAsc: (a, b) => a.name.localeCompare(b.name),
  };
  return list.sort(cmp[sortBy]);
}
function scoreCell(v: number | null, kind: string): string {
  if (v !== null) return `<span class="me-sc ${kind}">${v}</span>`;
  const why = kind === "ar" ? "该型号在 11/22 的 Arena 快照里没有评分（票数不足未进榜），不是 0 分" : "该来源未给出";
  return `<span class="me-none" title="${why}">—</span>`;
}
function rankText(m: Model): string {
  const parts: string[] = [];
  if (m.aaRank) parts.push("AA 指数第 " + m.aaRank);
  if (m.arRank) parts.push("Arena 第 " + m.arRank);
  return parts.join(" · ");
}
function renderTable(list: Model[]): void {
  $("me-tbody").innerHTML = list.map((m) => `<tr data-id="${esc(m.id)}">
      <td><a class="me-mn" href="${esc(m.buy)}" target="_blank" rel="noopener" title="前往 ${esc(m.vendor)} 官网">${esc(m.name)}</a><div class="me-mid"${rankText(m) ? ` title="${esc(rankText(m))}"` : ""}>${esc(m.vendor)}</div></td>
      <td class="c"><span class="me-rt">${costText(m.cost)}</span></td>
      <td class="c">${scoreCell(m.aa, "aa")}</td>
      <td class="c">${scoreCell(m.arena, "ar")}</td>
      <td class="me-tcell">${traitTags(m)}</td>
      <td><a class="me-buy" href="${esc(m.buy)}" target="_blank" rel="noopener" title="前往 ${esc(m.vendor)} 官网">官网 ↗</a></td>
    </tr>`).join("") || `<tr><td colspan="6" style="padding:22px;text-align:center;color:#9a9287">没有匹配的模型</td></tr>`;

  $("me-tbody").querySelectorAll("tr[data-id]").forEach((tr) => {
    const id = (tr as HTMLElement).dataset.id as string;
    const m = MODELS.find((x) => x.id === id) as Model;
    /* 点模型行 = 打开厂商官网；悬停 = 在下方展示介绍，不改变图上的固定选中 */
    (tr as HTMLElement).onclick = () => window.open(m.buy, "_blank", "noopener");
    (tr as HTMLElement).onmouseenter = () => {
      tr.classList.add("hov");
      const d = document.querySelector(`.me-dot[data-id="${id}"]`);
      if (d) d.classList.add("dim");
      showInfo(m);
    };
    (tr as HTMLElement).onmouseleave = () => {
      tr.classList.remove("hov");
      const d = document.querySelector(`.me-dot[data-id="${id}"]`);
      if (d) d.classList.remove("dim");
      if (selectedId) { const s = MODELS.find((x) => x.id === selectedId); if (s) showInfo(s); }
    };
  });
  syncFade();
}

/* 列表底部的渐隐：还有内容没滚到底时才淡出，滚到底就收起来，
   否则最后一行会被永久压暗（表格高度现在正好填满右卡，能滚到底） */
const tblEl = document.querySelector(".me-tbl");
const tblWrap = document.querySelector(".me-tbl-wrap");
function syncFade(): void {
  if (!tblEl || !tblWrap) return;
  const more = tblEl.scrollTop + tblEl.clientHeight < tblEl.scrollHeight - 2;
  tblWrap.classList.toggle("at-end", !more);
}
if (tblEl) tblEl.addEventListener("scroll", syncFade, { passive: true });
/* 特点筛选：多选按「同时满足」过滤（选长上下文 + 代码 = 两样都要），与厂商/搜索叠加 */
function renderTraits(): void {
  const pool = MODELS.filter((m) => inSeries(m) && inQuery(m));
  const html = TRAITS.map((t) => {
    const n = pool.filter((m) => (m.traits || []).includes(t.key)).length;
    if (!n) return "";
    return `<button class="me-chip me-tchip ${activeTraits.includes(t.key) ? "on" : ""}"
      data-t="${t.key}" title="${t.label}：${n} 个模型">${t.label}<i>${n}</i></button>`;
  }).join("");
  $("me-traits").innerHTML = html + (activeTraits.length
    ? `<button class="me-chip me-tclear" data-clear="1">清除 ${activeTraits.length} 项</button>` : "");
  $("me-traits").querySelectorAll(".me-chip").forEach((b) => {
    const el = b as HTMLElement;
    el.onclick = () => {
      if (el.dataset.clear) activeTraits = [];
      else {
        const k = el.dataset.t as string;
        activeTraits = activeTraits.includes(k) ? activeTraits.filter((x) => x !== k) : [...activeTraits, k];
      }
      renderTraits(); renderAll();
    };
  });
}

function traitTags(m: Model, max = 2): string {
  const keys = m.traits || [];
  if (!keys.length) return `<span class="me-none">—</span>`;
  const show = keys.slice(0, max)
    .map((k) => `<i class="me-tt" title="${esc(T_LABEL[k] || k)}">${esc(T_SHORT[k] || k)}</i>`).join("");
  const rest = keys.slice(max).map((k) => T_LABEL[k] || k);
  return show + (rest.length
    ? `<i class="me-tt more" title="${esc(rest.join(" / "))}">+${rest.length}</i>` : "");
}

function renderAll(): void {
  const list = getFiltered();
  $("me-count").textContent = `${list.length} / ${MODELS.length}`;
  renderTable(list);
  if (selectedId) markSelected(selectedId);
  drawChart();
}
function markSelected(id: string): void {
  selectedId = id;
  document.querySelectorAll(".me-dot").forEach((el) => {
    const on = (el as HTMLElement).dataset.id === id;
    el.setAttribute("stroke", on ? "currentColor" : "var(--me-bg)");
    el.setAttribute("stroke-width", on ? "3" : "2");
  });
  syncRecSel();
  const rows = $("me-tbody").querySelectorAll("tr");
  rows.forEach((tr) => (tr as HTMLElement).classList.toggle("sel", (tr as HTMLElement).dataset.id === id));
}
function showInfo(m: Model): void {
  $("me-info").innerHTML = `
    <div class="nm">${esc(m.name)}</div>
    <div class="kvs">
      <div class="kv">$/任务<b>${costText(m.cost)}</b></div>
      <div class="kv">AA<b>${m.aa ?? "—"}</b></div>
      <div class="kv">Arena<b>${m.arena ?? "—"}</b></div>
    </div>
    ${m.aaRank || m.arRank ? `<div class="rk">${[
      m.aaRank ? "AA 第 " + m.aaRank : "",
      m.arRank ? "Arena 第 " + m.arRank : "",
    ].filter(Boolean).join(" · ")}</div>` : ""}
    ${(m.traits || []).length ? `<div class="trs">${m.traits.map((t) => `<i>${esc(T_LABEL[t] || t)}</i>`).join("")}</div>` : ""}
    <div class="dsc">${esc(m.desc)}</div>
    <a class="buy" href="${esc(m.buy)}" target="_blank" rel="noopener">前往官网 ↗</a>`;
}
function selectModel(id: string): void {
  const m = MODELS.find((x) => x.id === id);
  if (!m) return;
  if (!passFilter(m)) {
    activeSeries = "全部"; keyword = ""; onlyScore = false; activeTraits = [];
    ($("me-q") as HTMLInputElement).value = "";
    ($("me-only") as HTMLInputElement).checked = false;
    renderChips(); renderTraits(); renderAll();
  }
  markSelected(id);
  showInfo(m);
}

/* ---------- 绑定 ---------- */
document.querySelectorAll(".me-seg button").forEach((b) => {
  (b as HTMLElement).onclick = () => {
    chartMode = (b as HTMLElement).dataset.mode as Mode;
    document.querySelectorAll(".me-seg button").forEach((t) => t.classList.toggle("on", t === b));
    drawChart();
  };
});
($("me-q") as HTMLInputElement).oninput = (e) => { keyword = (e.target as HTMLInputElement).value.trim(); renderTraits(); renderAll(); };
($("me-sort") as HTMLSelectElement).onchange = (e) => { sortBy = (e.target as HTMLSelectElement).value; renderAll(); };
($("me-only") as HTMLInputElement).onchange = (e) => { onlyScore = (e.target as HTMLInputElement).checked; renderAll(); };

/* 数据口径浮层：点按钮才展开，点空白处或按 Esc 收起（不占版面高度） */
const noteBtn = document.getElementById("me-note-btn");
const notePop = document.getElementById("me-note-pop") as HTMLElement | null;
if (noteBtn && notePop) {
  const setNote = (on: boolean): void => {
    notePop.hidden = !on;
    noteBtn.setAttribute("aria-expanded", String(on));
  };
  noteBtn.addEventListener("click", (e) => { e.stopPropagation(); setNote(notePop.hidden); });
  notePop.addEventListener("click", (e) => e.stopPropagation());
  document.addEventListener("click", () => { if (!notePop.hidden) setNote(false); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !notePop.hidden) setNote(false); });
}

window.addEventListener("resize", () => drawChart());
/* 面板拖宽、右侧表格行数变化都会改左栏高度，只监听 window.resize 会漏掉 */
const plotEl = document.getElementById("me-plot");
if (plotEl && typeof ResizeObserver !== "undefined") {
  let rt = 0;
  new ResizeObserver(() => {
    window.clearTimeout(rt);
    rt = window.setTimeout(() => drawChart(), 90);
  }).observe(plotEl);
}

/* ---------- init ---------- */
($("me-count-models") as HTMLElement).textContent = String(MODELS.length);
($("me-count-aa") as HTMLElement).textContent = String(MODELS.filter((m) => m.aa !== null).length);
($("me-count-arena") as HTMLElement).textContent = String(MODELS.filter((m) => m.arena !== null).length);
const costs = MODELS.map((m) => m.cost).filter((v): v is number => v !== null);
($("me-count-cost") as HTMLElement).textContent =
  "$" + Math.min(...costs).toFixed(2) + "–" + Math.max(...costs).toFixed(2);
renderChips(); renderTraits(); renderAll();
$("me-info").innerHTML = `<div class="ph">点左侧圆点查看模型介绍；点右侧任意行直接打开厂商官网。横轴是单任务美元成本（对数刻度），纵轴是第三方跑分——两者不是同一件事，前沿线只标「同价位没有更强」的模型。</div>`;
