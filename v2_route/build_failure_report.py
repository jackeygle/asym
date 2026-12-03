"""Build a portable, offline report from the failure-audit snapshot and traces."""
import csv
import html
import json
import shutil
from collections import defaultdict
from pathlib import Path

from audit_failures import OUT, ROOT, write_csv


def read(path):
    return list(csv.DictReader(path.open())) if path.exists() else []


def table(rows, columns):
    return '<table><thead><tr>' + ''.join(f'<th>{html.escape(label)}</th>' for _, label in columns) + (
        '</tr></thead><tbody>') + ''.join('<tr>' + ''.join(
        f'<td>{html.escape(str(row.get(key, "")))}</td>' for key, _ in columns) + '</tr>'
        for row in rows) + '</tbody></table>'


def main():
    rows = read(OUT / 'all_outcomes.csv')
    failures = read(OUT / 'failures.csv')
    inventory = json.loads((OUT / 'inventory.json').read_text())
    replays = OUT / 'replays'
    replays.mkdir(exist_ok=True)
    legacy = ROOT / 'runs/v2/previous-replays'
    if not legacy.exists():
        legacy = ROOT / 'runs/v2/replays'
    for path in sorted(legacy.glob('*')):
        if path.suffix in ('.gif', '.csv'):
            shutil.copy2(path, replays / path.name)
    group_for = {(r['split'], r['seed']): r['group'] for r in rows
                 if r['group'] in ('behind', 'front')}
    diagnostic_tables = []
    enriched = []
    paired_changes = []
    for filename in ('diagnostics.csv', 'cohort.csv', 'cohort_oracle_matched.csv'):
        diagnostics = read(OUT / filename)
        groups = defaultdict(list)
        for row in diagnostics:
            row['group'] = group_for.get((row['split'], row['seed']), 'example')
            trace = read(OUT / 'traces' / f"{row['split']}-{row['seed']}-{row['mode']}.csv")
            tail = trace[-30:]
            symptoms = []
            if row['success'] == '0':
                stalled = float(row['tail_block_motion']) < .002
                if stalled and sum(int(t['wall']) for t in tail) >= 15:
                    symptoms.append('物体贴 dock 墙停滞')
                if stalled and sum(int(t['pin_wall']) for t in tail) >= 15:
                    symptoms.append('推杆被 dock 墙挡住')
                if sum(max(abs(float(t['pin_x'])), abs(float(t['pin_y']))) > .29 for t in tail) >= 15:
                    symptoms.append('推杆接近工作区边界')
                if stalled and sum(int(t['pin_block']) for t in tail) <= 3:
                    symptoms.append('物体停滞且缺少推杆接触')
                if int(row['false_stop_steps']):
                    symptoms.append('视觉到位判定与真值不一致')
                if not symptoms:
                    symptoms.append('超时；需要查看完整接触过程')
            row['symptoms'] = '；'.join(symptoms)
            row['experiment'] = filename
            enriched.append(row)
            groups[(row['group'], row['split'], row['mode'])].append(row)
        summary = []
        for (group, split, mode), runs in sorted(groups.items()):
            summary.append(dict(group=group, split=split, mode=mode, total=len(runs),
                                success=sum(int(r['success']) for r in runs)))
        diagnostic_tables.append((filename, table(summary, [('group', '起始组'), ('split', '分布'),
            ('mode', '控制方式'), ('success', '成功'), ('total', '复跑数')])))
        if filename == 'cohort.csv':
            matched = defaultdict(dict)
            for row in diagnostics + read(OUT / 'cohort_oracle_matched.csv'):
                row['group'] = group_for.get((row['split'], row['seed']), 'example')
                matched[(row['group'], row['split'], row['seed'])][row['mode']] = row
            for group in ('behind', 'front'):
                for mode in ('oracle_matched', 'rgb_staged'):
                    pairs = [runs for (g, _, _), runs in matched.items()
                             if g == group and 'rgb_A' in runs and mode in runs]
                    paired_changes.append(dict(group=group, comparison=mode, paired=len(pairs),
                        baseline_success=sum(int(p['rgb_A']['success']) for p in pairs),
                        comparison_success=sum(int(p[mode]['success']) for p in pairs),
                        gained=sum(p['rgb_A']['success'] == '0' and p[mode]['success'] == '1' for p in pairs),
                        lost=sum(p['rgb_A']['success'] == '1' and p[mode]['success'] == '0' for p in pairs)))
    write_csv(OUT / 'diagnostic_symptoms.csv', enriched)
    (OUT / 'paired_comparisons.json').write_text(json.dumps(paired_changes, indent=2) + '\n')
    evidence = []
    for seed, text in [
        (920417, '旧轨迹：第 200 步距离 13.45 cm、角度误差约 90°，累计切换 5 次，物体持续贴墙。真值控制对照仍会卡墙，说明控制逻辑本身存在问题。'),
        (921202, '旧轨迹：已到开口侧，但末段距离停在 8.51 cm，切换 4 次仍无进展。当前同种子 RGB 复跑成功，旧 GIF 不能作为本次修复前后的确定性对照；真值对照另观察到推杆被 dock 墙挡住。'),
        (922800, '旧轨迹：绕到开口侧后仍离目标 28.01 cm，末段失去有效接触。当前复跑也失败，但轨迹不同；优先检查接触点可达性、工作区边界及障碍物。'),
    ]:
        evidence.append(f'<article><h3>Seed {seed}</h3><p>{text}</p>'
                        f'<a href="replays/{seed}.gif"><img loading="lazy" src="replays/{seed}.gif" alt="失败回放 {seed}"></a>'
                        f'<p><a href="replays/{seed}.csv">旧轨迹 CSV</a></p></article>')
    failure_rows = []
    for row in failures:
        r = dict(row)
        r['replay'] = '有（见上方 GIF）' if row['gif'] else '无现成 GIF，已保留种子和配置'
        failure_rows.append(r)
    counts_table = table(inventory['groups'], [('evaluation', '输入类型'), ('group', '起始组'),
        ('split', '分布'), ('variant', '方案'), ('success', '成功'), ('total', '总数'), ('failed', '失败')])
    failure_table = table(failure_rows, [('source', '原文件'), ('group', '起始组'), ('split', '分布'),
        ('seed', '种子'), ('variant', '方案'), ('crossed', '曾到开口侧'), ('mouth', '曾到开口区'),
        ('switches', '切换次数'), ('replay', 'GIF')])
    diagnostics_html = ''.join(f'<h3>{name}</h3>{body}' for name, body in diagnostic_tables)
    diagnostics_html += '<h3>同布局配对比较（以 rgb_A 为基线）</h3>' + table(paired_changes,
        [('group', '起始组'), ('comparison', '对照方式'), ('paired', '成对布局'),
         ('baseline_success', '基线成功'), ('comparison_success', '对照成功'),
         ('gained', '新成功'), ('lost', '原成功退化')])
    current_gifs = ''.join(f'<article><h3>{html.escape(p.stem)}</h3><a href="current_replays/{p.name}">'
                          f'<img loading="lazy" src="current_replays/{p.name}"></a></article>'
                          for p in sorted((OUT / 'current_replays').glob('*.gif')))
    new_source = ROOT / 'runs/v2/replays'
    if not (new_source / 'results.csv').exists():
        new_source = ROOT.parent / 'replace'
    new_rows = read(new_source / 'results.csv')
    new_section = ''
    if new_rows:
        new_out = OUT / 'new_replays'
        new_out.mkdir(exist_ok=True)
        shutil.copy2(new_source / 'results.csv', new_out / 'source_results.csv')
        notes = {
            '920200': '物体贴 dock 背面后长期停滞，优先检查物体绕墙路径。',
            '920417': '背墙卡住；真实位姿对照也失败，已经确认存在控制规划缺陷。',
            '920808': '物体到工作区左下边界后长期停滞，需检查推动接触点是否可达。',
            '921112': '物体被推向下边界，末段停滞。',
            '921202': '旧 B 回放到开口侧后停滞；当前复跑有成功结果，不能混作确定性修复对照。',
            '921303': '到开口侧后贴近右边界，未完成重新对齐和入槽。',
            '922201': '物体被推向右下边界；缺少边界可达性约束。',
            '922800': '物体被推到上边界后停滞，且距离 dock 仍较远。',
            '923304': '推杆停在灰色障碍物附近，红色物体几乎未移动；需接触数据确认阻挡来源。',
            '924006': '红色物体远离 dock，推杆先在 dock 附近停滞；推杆路径需独立避障。',
            '924202': '红色物体几乎未移动，推杆在 dock 内附近停滞；需核对推杆碰墙与估计位姿。',
            '924406': '红色物体仍远离 dock，推杆停在 dock 附近。',
            '925606': '末段物体和灰色障碍物靠近上边界，缺少可达接触点。',
            '925912': '反复推动后物体到右下边界，最终未对准 dock。',
            '926103': '红色物体几乎未移动，推杆先停在 dock 内附近；需核对碰墙与估计位姿。',
        }
        for row in new_rows:
            row['stage'] = ('成功' if row['success'] == '1' else '未到开口侧' if row['crossed'] == '0'
                            else '开口侧但未到槽前区域' if row['mouth'] == '0' else '到过槽前区域但未成功')
            row['visual_observation'] = notes.get(row['seed'], '')
            if row['gif']:
                shutil.copy2(new_source / row['gif'], new_out / row['gif'])
        write_csv(new_out / 'review.csv', new_rows)
        stage_counts = [dict(stage=stage, count=sum(r['stage'] == stage for r in new_rows)) for stage in
                        ('未到开口侧', '开口侧但未到槽前区域', '到过槽前区域但未成功', '成功')]
        new_gallery = ''.join('<article><h3>' + r['split'] + ' ' + r['seed'] + '</h3><p>' +
            r['stage'] + '。' + r['visual_observation'] + '</p><a href="new_replays/' + r['gif'] +
            '"><img loading="lazy" src="new_replays/' + r['gif'] + '"></a></article>'
            for r in new_rows if r['gif'])
        new_section = '<h2>用户重新生成的全部 B 回放</h2><p>64 局，6 成功、58 失败；已逐个查看关键帧。阶段计数来自结果 CSV；画面观察不等同于已经确认的接触根因。原始 GIF 全部复制保留。</p>' + table(stage_counts,
            [('stage', '到达阶段'), ('count', '局数')]) + '<p><a href="new_replays/review.csv">逐例结果与重点观察</a></p><details><summary>展开全部 58 个新失败 GIF</summary><div class="gallery">' + new_gallery + '</div></details>'
    content = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>V2 Route 失败审计</title>
<style>body{{font:16px/1.65 system-ui,sans-serif;max-width:1250px;margin:32px auto;padding:0 20px;color:#17233a}}h1,h2,h3{{line-height:1.3}}table{{border-collapse:collapse;font-size:14px;width:100%;margin:16px 0}}td,th{{border:1px solid #d5dce5;padding:6px;text-align:left}}th{{background:#edf2f7;position:sticky;top:0}}.scroll{{max-height:650px;overflow:auto}}.gallery{{display:flex;flex-wrap:wrap;gap:24px}}article{{flex:1;min-width:300px}}img{{max-width:100%;width:384px}}code{{background:#edf2f7}}a{{color:#175cd3}}</style>
<h1>V2 Route 失败审计</h1>
<p>本地评估快照：共 {inventory['rows']} 条结果，{inventory['failures']} 条失败记录；其中 RGB paired 已有 {inventory['paired_available']}/512 条。
失败记录按“分布 × 种子 × 方案”计数，不等于不同布局数量。评估尚未完成，不报告最终总体成功率。</p>
<p>这里的“背面”是物体质心在 dock 背侧（目标坐标系 front&lt;0），并非物体朝向相差 180°。</p>
<p><a href="failures.csv">全部失败 CSV</a> · <a href="all_outcomes.csv">全部结果 CSV</a> ·
<a href="diagnostic_symptoms.csv">复跑症状 CSV</a> · <a href="existing_replays.png">旧 GIF 抽帧总览</a></p>
{new_section}
<h2>原始评估统计</h2>{counts_table}
<h2>现有全部失败 GIF（3 个）</h2><p>保留原始 GIF 与轨迹，未把没有录像的失败伪装成已有录像。</p><div class="gallery">{''.join(evidence)}</div>
<h2>当前代码补充回放</h2><p>两例 oracle_A 失败，以及 921202 当前 RGB 成功对照。与旧 GIF 分开保存。</p><div class="gallery">{current_gifs}</div>
<h2>代码中的主要问题</h2>
<ol><li><b>物体路径没有考虑 dock 墙。</b>PushTeacher 将物体直接推向开口预备点；RecoveryController(12) 初始始终采用它，背面布局也相同。绕到物体背后的逻辑只考虑物体，不检查 dock 或其他障碍。920417 的真值对照证实视觉误差并非这一失败的必要条件。</li>
<li><b>推杆路径也没有考虑 dock 墙。</b>“绕物体”中间点与最终 aim 之间采用直线比例控制；即使物体已经到开口侧，推杆也可能从 dock 的另一侧直线穿墙。真值 921202 对照在末 30 步持续接触 dock 墙、物体停止移动。</li>
<li><b>绕行边界和接触点没有几何可行性检查。</b>StagingController 的阈值与预备点是固定数值；没有依据当前旋转的 L 形外轮廓检查碰撞，也没有验证目标位置是否给推杆留出工作空间。仅把推杆 aim 裁剪到工作区，不能保证推杆能从所需方向接触物体。</li>
<li><b>切换指标不能修复路径本身。</b>cost=距离+0.055×角度，只记录超过 9 mm 的最好值改善；连续 30 步未改善就清空状态并换控制器。绕行可能暂时远离目标，而换控制器又可能把已开始的绕行切回直推。B 只改进进展计分，没有增加避障能力。</li></ol>
<h2>同种子诊断对照</h2>
<p>rgb_A：当前基线；oracle_matched：相同控制器使用真实位姿，停止阈值也与 RGB 对齐（2 cm / 0.17 rad）；oracle_A：沿用原 --check 的真实位姿和环境到位判定（2.5 cm / 12°）；rgb_B：已有绕行进展计分；rgb_staged / oracle_staged：实验性从 staging 开始，后续恢复机制保持原样。
保留原始默认控制器。本次实验不把提前 staging 自动当作修复成功。</p>{diagnostics_html}
<p>当前复跑与旧 GIF 有轨迹差异，其中 921202 的当前基线成功。因此以上原始失败与当前对照分别记录，不能直接把差异归功于修改。当前对照固定使用 landmarks-24.pt，CPU 单线程，原始文件保留在 source_snapshot/。</p>
<h2>建议的改进顺序</h2><ol>
<li>加入带状态的物体绕 dock 路径：先绕到安全侧，再到开口外对齐，最后入 dock；路径需按当前 L 形轮廓和墙体做碰撞检查，避免每步阈值跳变。</li>
<li>独立规划推杆到接触点的无碰撞路径，考虑推杆半径、dock 墙和工作区边界；接触点不可达时换推动侧。</li>
<li>将恢复进展定义为当前阶段的路径进度，并区分“推杆正在重新就位”和“物体接触后仍卡住”。保留已选绕行侧与阶段。</li>
<li>先在真实位姿下验证控制，再加回 RGB；用相同种子成对统计新成功与退化，同时检查正面布局。补充边界、遮挡和接触状态的数据后再考虑重训视觉。</li></ol>
<h2>全部失败清单</h2><p>包括 RGB A/B、confirmation 和真值 check；不同配置的同一种子分别保留。</p><div class="scroll">{failure_table}</div>
</html>'''
    (OUT / 'index.html').write_text(content)
    scripts = OUT / 'scripts'
    scripts.mkdir(exist_ok=True)
    for name in ('audit_failures.py', 'build_failure_report.py', 'render_audit_examples.py'):
        shutil.copy2(ROOT / name, scripts / name)
    shutil.make_archive(str(OUT.parent / 'failure_audit'), 'zip', OUT)
    print(OUT / 'index.html')


if __name__ == '__main__':
    main()
