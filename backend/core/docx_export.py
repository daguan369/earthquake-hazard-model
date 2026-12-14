"""
地震危险性模型 — Word 文档导出模块

两份报告：
  - 预测报告：数据来自生产模型 hazard_model_v2（概率 + 50 年特征震级）
  - 回测报告：数据来自 v5 physics_engine（历史对照，**非认证基线**）

编制单位/责任人从环境变量读取（DOC_ORG / DOC_OWNER，见 .env.template），
开源版本不硬编码任何真实姓名或机构名。
"""
import json
import os
import io
from pathlib import Path

# 署名（可由部署方通过环境变量自定义；默认中性占位）
DOC_ORG = os.getenv("DOC_ORG", "Earthquake Hazard Model")
DOC_OWNER = os.getenv("DOC_OWNER", "Earthquake Hazard Model v2.1")


from .config import model_version, model_fingerprint


def _model_meta() -> dict:
    """版本与指纹统一由 backend.core.config 提供（源头是 MODEL_VERSION.json）。"""
    return {'version': model_version(), 'fingerprint': model_fingerprint()}
from datetime import datetime, timezone
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn, nsdecls
from docx.oxml import parse_xml


# ── 颜色定义 ──
COLOR_PRIMARY = "1F4E79"       # 深蓝
COLOR_ACCENT = "2E75B6"        # 中蓝
COLOR_LIGHT_BG = "D6E4F0"      # 浅蓝背景
COLOR_RED = "C00000"            # 红色（高风险）
COLOR_ORANGE = "ED7D31"         # 橙色（中风险）
COLOR_GREEN = "548235"          # 绿色（低风险/通过）
COLOR_GRAY = "808080"           # 灰色
COLOR_WHITE = "FFFFFF"
COLOR_LEGACY_BG = "FCE4D6"     # 旧版橙色背景
COLOR_NEW_BG = "D6E4F0"        # 新版蓝色背景


def _set_cell_shading(cell, color: str):
    """设置单元格底色"""
    shading_elm = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{color}" w:val="clear"/>')
    cell._tc.get_or_add_tcPr().append(shading_elm)


def _add_bordered_table(doc, rows_data, col_widths, headers=None, header_color=COLOR_PRIMARY):
    """创建带边框的表格"""
    table = doc.add_table(rows=len(rows_data), cols=len(col_widths))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # 设置表格宽度
    tbl = table._tbl
    tblPr = tbl.tblPr if tbl.tblPr is not None else parse_xml(f'<w:tblPr {nsdecls("w")}/>')
    tblW = parse_xml(f'<w:tblW {nsdecls("w")} w:w="5000" w:type="pct"/>')
    tblPr.append(tblW)

    for i, row_data in enumerate(rows_data):
        row = table.rows[i]
        for j, (text, width_pct) in enumerate(zip(row_data, col_widths)):
            cell = row.cells[j]
            # 设置宽度
            tcPr = cell._tc.get_or_add_tcPr()
            tcW = parse_xml(f'<w:tcW {nsdecls("w")} w:w="{int(width_pct * 50)}" w:type="pct"/>')
            tcPr.append(tcW)

            # 清除默认段落
            cell.paragraphs[0].clear()
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER

            if isinstance(text, tuple):
                content, bold, color = text
                run = p.add_run(str(content))
                run.bold = bold
                if color:
                    run.font.color.rgb = RGBColor.from_string(color)
            else:
                run = p.add_run(str(text))
                run.font.size = Pt(9)

            run.font.name = '微软雅黑'
            run._element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')

            # 表头行着色
            if i == 0 and header_color:
                _set_cell_shading(cell, header_color)
                run.font.color.rgb = RGBColor.from_string(COLOR_WHITE)
                run.font.size = Pt(10)
                run.bold = True

    return table


def _heading(doc, text: str, level: int = 1):
    """添加标题"""
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.name = '微软雅黑'
        run._element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')
    return h


def _para(doc, text: str, bold: bool = False, size: int = 10, align=None, color=None):
    """添加段落"""
    p = doc.add_paragraph()
    if align:
        p.alignment = align
    run = p.add_run(text)
    run.font.size = Pt(size)
    run.font.name = '微软雅黑'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')
    run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    return p


def generate_backtest_docx(data: dict) -> bytes:
    """
    生成回测评估报告 Word 文档

    Args:
        data: _build_backtest_response() 返回的完整回测数据

    Returns:
        .docx 文件的字节内容
    """
    doc = Document()

    # ── 页面设置 ──
    section = doc.sections[0]
    section.page_width = Cm(21.0)   # A4
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)

    # ── 样式设置 ──
    style = doc.styles['Normal']
    style.font.name = '微软雅黑'
    style.font.size = Pt(10)
    style.element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')

    acc = data.get('accuracy', {})
    params = data.get('params', {})
    legacy = acc.get('legacy', {})

    # ========== 封面标题 ==========
    _para(doc, '', size=6)
    _para(doc, '地震危险性模型', bold=True, size=22, align=WD_ALIGN_PARAGRAPH.CENTER, color=COLOR_PRIMARY)
    _para(doc, '回测评估报告（v5 场论引擎·非认证基线）', bold=True, size=16, align=WD_ALIGN_PARAGRAPH.CENTER, color=COLOR_ACCENT)
    _para(doc, '', size=6)

    # 分割线
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pPr = p._element.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="12" w:space="1" w:color="{COLOR_ACCENT}"/>'
        f'</w:pBdr>'
    )
    pPr.append(pBdr)

    _para(doc, '', size=6)
    _para(doc, 'v5 场论引擎 — 历史对照，非认证基线', size=10, align=WD_ALIGN_PARAGRAPH.CENTER, color=COLOR_GRAY)
    _para(doc, '参数: j=1.6065, Y₀=10.0 | 网格 0.5°×0.5° (360×720=259,200 点)', size=9, align=WD_ALIGN_PARAGRAPH.CENTER, color=COLOR_GRAY)
    _para(doc, '14 路数据源（8 活跃 + 6 预留）', size=9, align=WD_ALIGN_PARAGRAPH.CENTER, color=COLOR_GRAY)
    _para(doc, '', size=6)
    _para(doc, f'报告生成时间: {data.get("timestamp", datetime.now(timezone.utc).isoformat())}', size=9, align=WD_ALIGN_PARAGRAPH.CENTER, color=COLOR_GRAY)
    _para(doc, f'编制单位: {DOC_ORG}', size=9, align=WD_ALIGN_PARAGRAPH.CENTER, color=COLOR_GRAY)
    _para(doc, f'责任人: {DOC_OWNER}', size=9, align=WD_ALIGN_PARAGRAPH.CENTER, color=COLOR_GRAY)

    doc.add_page_break()

    # ========== 一、回测参数 ==========
    _heading(doc, '一、回测参数', level=1)
    _para(doc, f'回测天数: {acc.get("total_days", "N/A")} 天')
    _para(doc, f'预测窗口: {params.get("window_days", "N/A")} 天')
    _para(doc, f'最小震级: M≥{params.get("min_magnitude", "N/A")}')
    _para(doc, f'区域范围: {"仅中国 (18-54°N, 73-135°E)" if params.get("china_only") else "全球"}')
    _para(doc, f'每日Top-K预测: {params.get("top_k", "N/A")} 个')
    _para(doc, f'SMT匹配标准: A级≤100km/±0.5级, B级≤200km/±1.0级, C级≤300km/±1.5级')
    _para(doc, f'空间命中: ≤300km（不限震级差）')
    _para(doc, f'总预测数: {acc.get("total_predictions", 0)}')
    _para(doc, f'总实发地震: {acc.get("total_real_events", 0)} (M≥{params.get("min_magnitude", 4.0)})')
    _para(doc, '')

    # ========== 二、SMT v2.0 三级评估 ==========
    _heading(doc, '二、SMT 时空震级联合命中率 (v2.0)', level=1)
    _para(doc, 'SMT = 空间(Space) + 时间(Time) + 震级(Magnitude) 三要素同时满足。贪心去重，每事件只匹配最佳预测。')

    # SMT三级表格
    smt_table = doc.add_table(rows=4, cols=5)
    smt_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    smt_table.style = 'Table Grid'

    smt_headers = ['等级', '标准', '命中数', '精确率 (P)', '召回率 (R)']
    smt_data = [
        ('A', '≤100km, ±0.5级', acc.get('tier_a', {}).get('hits', 0),
         f'{acc.get("tier_a", {}).get("precision", 0)}%',
         f'{acc.get("tier_a", {}).get("recall", 0)}%'),
        ('B', '≤200km, ±1.0级', acc.get('tier_b', {}).get('hits', 0),
         f'{acc.get("tier_b", {}).get("precision", 0)}%',
         f'{acc.get("tier_b", {}).get("recall", 0)}%'),
        ('C', '≤300km, ±1.5级', acc.get('tier_c', {}).get('hits', 0),
         f'{acc.get("tier_c", {}).get("precision", 0)}%',
         f'{acc.get("tier_c", {}).get("recall", 0)}%'),
    ]

    for j, h in enumerate(smt_headers):
        cell = smt_table.rows[0].cells[j]
        cell.paragraphs[0].clear()
        run = cell.paragraphs[0].add_run(h)
        run.bold = True
        run.font.size = Pt(9)
        run.font.name = '微软雅黑'
        run._element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')
        _set_cell_shading(cell, COLOR_PRIMARY)
        run.font.color.rgb = RGBColor.from_string(COLOR_WHITE)

    for i, (grade, standard, hits, precision, recall) in enumerate(smt_data):
        row = smt_table.rows[i + 1]
        for j, val in enumerate([grade, standard, str(hits), precision, recall]):
            cell = row.cells[j]
            cell.paragraphs[0].clear()
            run = cell.paragraphs[0].add_run(str(val))
            run.font.size = Pt(9)
            run.font.name = '微软雅黑'
            run._element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        if i == 2:  # C级高亮
            for j in range(5):
                _set_cell_shading(row.cells[j], COLOR_LIGHT_BG)

    _para(doc, '')

    # 空间命中率
    _heading(doc, '三、空间命中率', level=1)
    _para(doc, f'空间命中率: {acc.get("spatial_hr", 0)}%')
    _para(doc, f'  = (SMT-C命中 {acc.get("tier_c", {}).get("hits", 0)} + 纯空间命中 {acc.get("spatial_hits", 0)}) / 总预测 {acc.get("total_predictions", 0)} × 100%')
    _para(doc, f'  = {acc.get("total_spatial_all", acc.get("tier_c", {}).get("hits", 0) + acc.get("spatial_hits", 0))} / {acc.get("total_predictions", 0)} × 100% = {acc.get("spatial_hr", 0)}%')
    _para(doc, f'纯空间命中率: {acc.get("spatial_only_hr", 0)}% (仅位置≤300km，不含SMT-C)')

    # ========== 四、加权综合指标 ==========
    _heading(doc, '四、加权综合指标', level=1)
    _para(doc, f'加权SMT命中率 (W-SMT): {acc.get("w_smt", 0)}%')
    _para(doc, f'Molchan增益: {acc.get("molchan_gain", 0):.4f} (正值为优于随机)')
    _para(doc, f'R-Score: {acc.get("r_score", 0):.4f}')
    _para(doc, '')

    # ========== 五、新旧算法对比 ==========
    _heading(doc, '五、新旧算法对比', level=1)
    _para(doc, '旧版算法: 每预测独立匹配（无贪心去重），一事件可被多预测匹配，SMT=200km/±1.0级')
    _para(doc, '新版算法 (v2.0): 贪心去重，每事件只匹配最佳预测，三级分层评估')

    cmp_table = doc.add_table(rows=6, cols=4)
    cmp_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cmp_table.style = 'Table Grid'

    cmp_headers = ['指标', '旧版算法', 'v2.0 (SMT-C)', '说明']
    cmp_data = [
        ('SMT命中数', str(legacy.get('smt_hits', 0)), str(acc.get('tier_c', {}).get('hits', 0)),
         'v2.0贪心去重各事件唯一'),
        ('SMT命中率', f'{legacy.get("smt_hr", 0)}%', f'{acc.get("tier_c", {}).get("precision", 0)}%',
         '旧版一事件多匹配→偏高'),
        ('空间命中数', str(legacy.get('spatial_hits', 0)),
         str(acc.get('total_spatial_all', acc.get('tier_c', {}).get('hits', 0) + acc.get('spatial_hits', 0))),
         'v2.0=SMT-C+纯空间命中'),
        ('空间命中率', f'{legacy.get("spatial_hr", 0)}%', f'{acc.get("spatial_hr", 0)}%',
         'v2.0含SMT-C命中'),
        ('总预测数', str(legacy.get('total_pred', acc.get('total_predictions', 0))),
         str(acc.get('total_predictions', 0)), ''),
    ]

    for j, h in enumerate(cmp_headers):
        cell = cmp_table.rows[0].cells[j]
        cell.paragraphs[0].clear()
        run = cell.paragraphs[0].add_run(h)
        run.bold = True
        run.font.size = Pt(9)
        run.font.name = '微软雅黑'
        run._element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        _set_cell_shading(cell, COLOR_PRIMARY)
        run.font.color.rgb = RGBColor.from_string(COLOR_WHITE)

    for i, (indicator, old_val, new_val, note) in enumerate(cmp_data):
        row = cmp_table.rows[i + 1]
        for j, val in enumerate([indicator, old_val, new_val, note]):
            cell = row.cells[j]
            cell.paragraphs[0].clear()
            run = cell.paragraphs[0].add_run(str(val))
            run.font.size = Pt(9)
            run.font.name = '微软雅黑'
            run._element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            if j == 1:
                _set_cell_shading(cell, COLOR_LEGACY_BG)
            elif j == 2:
                _set_cell_shading(cell, COLOR_NEW_BG)

    _para(doc, '')

    # ========== 六、逐日明细摘要 ==========
    daily = data.get('daily_breakdown', [])
    if daily:
        _heading(doc, '六、逐日回测明细', level=1)
        _para(doc, f'共 {len(daily)} 天回测数据，以下为{"最近20天摘要" if len(daily) > 20 else "全部数据"}：')

        recent = daily[-20:] if len(daily) > 20 else daily
        detail_table = doc.add_table(rows=len(recent) + 1, cols=7)
        detail_table.alignment = WD_TABLE_ALIGNMENT.CENTER
        detail_table.style = 'Table Grid'

        d_headers = ['日期', '预测数', '事件数', 'SMT-A', 'SMT-B', 'SMT-C', '旧版SMT-HR']
        for j, h in enumerate(d_headers):
            cell = detail_table.rows[0].cells[j]
            cell.paragraphs[0].clear()
            run = cell.paragraphs[0].add_run(h)
            run.bold = True
            run.font.size = Pt(8)
            run.font.name = '微软雅黑'
            run._element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            _set_cell_shading(cell, COLOR_ACCENT)
            run.font.color.rgb = RGBColor.from_string(COLOR_WHITE)

        for i, day in enumerate(recent):
            row = detail_table.rows[i + 1]
            vals = [
                day.get('date', ''),
                str(day.get('n_predictions', 0)),
                str(day.get('n_future_events', 0)),
                str(day.get('hits_a', 0)),
                str(day.get('hits_b', 0)),
                str(day.get('hits_c', 0)),
                f'{day.get("legacy_smt_hr", 0)}%',
            ]
            for j, val in enumerate(vals):
                cell = row.cells[j]
                cell.paragraphs[0].clear()
                run = cell.paragraphs[0].add_run(val)
                run.font.size = Pt(7)
                run.font.name = '微软雅黑'
                run._element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')
                cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

    # ========== 七、方法说明 ==========
    doc.add_page_break()
    _heading(doc, '七、方法说明', level=1)
    _para(doc, '1. 理论基础: 本报告的回测对象是 v5 场论引擎（EDF 场 + 梯度/曲率异常），属历史对照引擎，不是 v2.1.1 的认证基线；认证口径见仓库 eval_production.py 与 rolling_backtest.py。')
    _para(doc, '2. 预测生成: 每日对259,200个网格点计算EDF场，按风险排序取Top-K个警报点，每个警报包含经纬度、预测震级、置信度和风险等级。')
    _para(doc, '3. 回测方法: Walk-Forward时间窗口回测，每天独立的引擎状态（无数据泄漏），预测未来N天窗口内的事件。')
    _para(doc, '4. SMT匹配标准:')
    _para(doc, '   A级（严格）: 空间≤100km AND 时间≤窗口天 AND 震级差≤0.5')
    _para(doc, '   B级（标准）: 空间≤200km AND 时间≤窗口天 AND 震级差≤1.0')
    _para(doc, '   C级（宽松）: 空间≤300km AND 时间≤窗口天 AND 震级差≤1.5')
    _para(doc, '5. 贪心去重: 每个实发地震事件只匹配最优的预测，防止一个事件被多次计入。')
    _para(doc, '6. 空间命中率: 仅要求位置≤300km，不限制震级差，作为SMT命中的上界参考。')
    _para(doc, '   v2.0的空间命中率 = (SMT-C命中 + 纯空间命中) / 总预测数，包含SMT-C的贡献。')
    _para(doc, '7. Molchan增益: 衡量预测能力相比随机基线（B级200km圆形区域覆盖面积/地球表面积）的提升，正值表示优于随机猜测。')
    _para(doc, '')

    # 页脚
    _para(doc, '— 报告结束 —', size=9, align=WD_ALIGN_PARAGRAPH.CENTER, color=COLOR_GRAY)
    _para(doc, '本报告由地震预测大模型系统自动生成，数据来源为USGS地震目录及多源地球物理观测数据。', size=8, align=WD_ALIGN_PARAGRAPH.CENTER, color=COLOR_GRAY)

    # 保存到字节流
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def generate_predictions_docx(data: dict) -> bytes:
    """
    生成预测报告 Word 文档

    Args:
        data: 预测API返回的完整数据

    Returns:
        .docx 文件的字节内容
    """
    doc = Document()

    # ── 页面设置 ──
    section = doc.sections[0]
    section.page_width = Cm(29.7)   # A4 横向
    section.page_height = Cm(21.0)
    section.orientation = WD_ORIENT.LANDSCAPE
    new_width, new_height = section.page_height, section.page_width
    section.page_width = new_width
    section.page_height = new_height
    section.top_margin = Cm(1.5)
    section.bottom_margin = Cm(1.5)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)

    style = doc.styles['Normal']
    style.font.name = '微软雅黑'
    style.font.size = Pt(9)
    style.element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')

    predictions = data.get('top_predictions', data.get('predictions', []))

    # ========== 封面 ==========
    _para(doc, '地震危险性模型', bold=True, size=20, align=WD_ALIGN_PARAGRAPH.CENTER, color=COLOR_PRIMARY)
    _para(doc, '概率性地震危险性评估报告', bold=True, size=16, align=WD_ALIGN_PARAGRAPH.CENTER, color=COLOR_ACCENT)
    _para(doc, '', size=4)
    _m = _model_meta()
    _para(doc, f'模型: hazard_model_v2 (MSK + ETAS + 观测率锚定) | 版本 {_m["version"]}',
          size=9, align=WD_ALIGN_PARAGRAPH.CENTER, color=COLOR_GRAY)
    _para(doc, '本报告为概率性危险性评估，不是确定性地震预报', size=9,
          align=WD_ALIGN_PARAGRAPH.CENTER, color=COLOR_GRAY)
    _para(doc, '', size=4)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pPr = p._element.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="12" w:space="1" w:color="{COLOR_ACCENT}"/>'
        f'</w:pBdr>'
    )
    pPr.append(pBdr)

    _para(doc, '', size=4)
    _para(doc, f'预测时段: {data.get("days", "N/A")} 天', size=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    _para(doc, f'生成时间: {data.get("timestamp", data.get("generated_at", datetime.now(timezone.utc).isoformat()))}', size=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    _para(doc, f'预测总数: {len(predictions)} 个风险点', size=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    _para(doc, f'编制单位: {DOC_ORG} | 责任人: {DOC_OWNER}', size=9, align=WD_ALIGN_PARAGRAPH.CENTER, color=COLOR_GRAY)
    _para(doc, '')

    # ========== 预测列表 ==========
    _heading(doc, '预测警报列表', level=1)
    _para(doc, f'共 {len(predictions)} 个预测风险点，按风险排序：')

    # 创建预测表格
    n_cols = 8
    headers = ['排名', '纬度', '经度', '预测震级', '置信度', '风险等级', '预计时间(h)', '主导信号']

    table = doc.add_table(rows=len(predictions) + 1, cols=n_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = 'Table Grid'

    # 表头
    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.paragraphs[0].clear()
        run = cell.paragraphs[0].add_run(h)
        run.bold = True
        run.font.size = Pt(8)
        run.font.name = '微软雅黑'
        run._element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        _set_cell_shading(cell, COLOR_PRIMARY)
        run.font.color.rgb = RGBColor.from_string(COLOR_WHITE)

    # 数据行
    for i, pred in enumerate(predictions):
        row = table.rows[i + 1]
        risk = pred.get('risk_level', '')
        lat = pred.get('lat', 0)
        lon = pred.get('lon', 0)
        mag = pred.get('magnitude', 0)
        conf = pred.get('confidence', 0)
        hours = pred.get('predicted_in_hours', 0)
        signal = pred.get('dominant_signal', '')

        vals = [
            str(i + 1),
            f'{lat:.2f}°',
            f'{lon:.2f}°',
            f'M{mag:.1f}',
            f'{conf:.1%}' if isinstance(conf, float) and conf < 1 else f'{conf:.1f}',
            risk,
            f'{hours:.0f}',
            signal,
        ]

        # 风险等级着色
        risk_color = None
        if '极高' in str(risk):
            risk_color = COLOR_RED
        elif '高' in str(risk):
            risk_color = COLOR_ORANGE
        elif '中' in str(risk):
            risk_color = COLOR_ACCENT

        for j, val in enumerate(vals):
            cell = row.cells[j]
            cell.paragraphs[0].clear()
            run = cell.paragraphs[0].add_run(val)
            run.font.size = Pt(8)
            run.font.name = '微软雅黑'
            run._element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

            if j == 5 and risk_color:  # 风险等级列着色
                run.font.color.rgb = RGBColor.from_string(risk_color)
                run.bold = True

            if i % 2 == 0:
                _set_cell_shading(cell, "F2F7FB")

    # 地理位置说明
    _para(doc, '')
    _heading(doc, '重点关注区域', level=2)

    # 按区域分组
    from collections import Counter
    regions = Counter()
    for pred in predictions[:20]:  # Top-20区域统计
        lat = pred.get('lat', 0)
        lon = pred.get('lon', 0)
        if -10 <= lat <= 60 and 70 <= lon <= 140:
            regions['东亚-东南亚'] += 1
        elif -10 <= lat <= 60 and 140 <= lon <= 180:
            regions['西北太平洋'] += 1
        elif -60 <= lat <= 60 and -180 <= lon <= -60:
            regions['美洲'] += 1
        elif -30 <= lat <= 60 and -30 <= lon <= 70:
            regions['地中海-中东'] += 1
        else:
            regions['其他区域'] += 1

    for region, count in regions.most_common():
        _para(doc, f'  • {region}: {count} 个预测点')

    # 方法说明
    _para(doc, '')
    _heading(doc, '方法说明', level=2)
    _para(doc, '本报告使用生产模型 hazard_model_v2：以多尺度空间核描述地震丛集的空间分布，'
               '叠加 ETAS 余震衰减项，并用观测到的全球年频度做锚定，'
               '得到每个 0.5°×0.5° 格点在未来窗口内发生 M≥m 事件的超越概率。')
    _para(doc, '震级口径：表中“特征震级”是该格点 50 年内的矩等效最大预期震级（M50），'
               '不代表某次即将发生的地震震级，也不是预测发生时间。')
    _para(doc, '风险分级按年化超越概率划分：极高 ≥20%、高 5–20%、中 1–5%、低 <1%，与网页端口径完全一致。')
    _para(doc, '方法验证：在留出的 TEST 窗口（2022–2026，不参与任何调参）上，'
               'Top-1% 格点可捕捉 M≥5/6/7 事件 62.0% / 65.4% / 60.9%，'
               '信息增益 4.72 / 4.85 / 4.46 bit；复算脚本见仓库 eval_production.py。')
    _para(doc, '')
    _para(doc, '注意：本报告为概率性危险性评估，不构成确定性地震预报，也不能替代官方发布的预警信息。',
          bold=True, color=COLOR_RED, size=9)
    _para(doc, '')
    _para(doc, '— 报告结束 —', size=9, align=WD_ALIGN_PARAGRAPH.CENTER, color=COLOR_GRAY)

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
