# -*- coding: utf-8 -*-
"""SHAP 중요도와 부문별 forest plot을 Safety Science 게재본 스타일로 그린다.
스타일 근거는 make_fig.py 머리말과 같다.
"""
import re, io, sys, os
sys.path = [p for p in sys.path if 'scratchpad' not in p.replace('\\', '/')]
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = 'newfigs'
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman'],
    'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
    'xtick.major.size': 3, 'ytick.major.size': 3,
    'axes.spines.top': False, 'axes.spines.right': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})

# ── SHAP 중요도 ──────────────────────────────────────────────
src = None
for enc in ('utf-8', 'cp949'):
    try:
        src = open('repo/src/reanalysis/outputs/r08_report.txt', encoding=enc,
                   errors='replace').read(); break
    except Exception:
        continue
i = src.find('안전관리 변수(독립·조절)만 추린 순위')
block = src[i:i + 1400]
rows = []
for m in re.finditer(r'\s*(\d+)\s+(\S+)\s+([\d.]+)\s+\[\s*([\d.]+),\s*([\d.]+)\]', block):
    rows.append((m.group(2), float(m.group(3)), float(m.group(4)), float(m.group(5))))
# 본문 3.2의 표기를 그대로 쓴다
LAB = {
    '인증보유': 'OHSMS certification',
    '고용노동부감독': 'Labor inspection',
    '작업중지권': 'Ability to refuse unsafe work',
    '교육훈련도움': 'Usefulness of safety training',
    '정리정돈상태': 'Housekeeping',
    '작업반장기여': 'Foreman contribution',
    '전문지도': 'Expert guidance',
    '위원회수준': 'OHS committee',
    '안전보건공단지원': 'Public agency support',
    '위험성평가수준': 'Risk-assessment documentation',
    '안전조직수준': 'Dedicated safety department',
}
rows = [(LAB.get(k, k), v, lo, hi) for k, v, lo, hi in rows]
print('SHAP 변수 %d개' % len(rows))
for r in rows:
    print('   %-32s %.5f [%.5f, %.5f]' % r)

fig, ax = plt.subplots(figsize=(5.5, 3.5))          # 140 mm
y = np.arange(len(rows))[::-1]
val = [r[1] for r in rows]
lo = [r[1] - r[2] for r in rows]
hi = [r[3] - r[1] for r in rows]
ax.barh(y, val, height=0.62, color='0.82', edgecolor='black', linewidth=0.7, zorder=2)
ax.errorbar(val, y, xerr=[lo, hi], fmt='none', ecolor='black', elinewidth=0.7,
            capsize=2, capthick=0.7, zorder=3)
ax.set_yticks(y)
ax.set_yticklabels([r[0] for r in rows])
ax.set_xlabel(r'Mean $|$SHAP$|$ on the log rate scale')
ax.set_xlim(0, max(r[3] for r in rows) * 1.04)
ax.spines['left'].set_visible(True)
fig.subplots_adjust(left=0.40, right=0.975, top=0.97, bottom=0.145)
fig.savefig(OUT + '/fig3_shap_importance.pdf')
fig.savefig(OUT + '/fig3_shap_importance.png', dpi=600)
plt.close(fig)

# ── 부문별 forest ────────────────────────────────────────────
F = [('Construction (development sample)', 0.709, 0.514, 0.978, 's'),
     ('Manufacturing (held out)',           0.799, 0.575, 1.110, 's'),
     ('Services (held out)',                0.636, 0.404, 1.002, 's'),
     ('Held-out sectors pooled',            0.739, 0.566, 0.964, 'D'),
     ('All three sectors pooled',           0.727, 0.592, 0.892, 'D')]
fig, ax = plt.subplots(figsize=(5.5, 2.5))
y = np.arange(len(F))[::-1]
for yi, (lab, est, l, h, mk) in zip(y, F):
    ax.plot([l, h], [yi, yi], '-', color='black', lw=0.9, zorder=2)
    ax.plot([est], [yi], mk, ms=5 if mk == 'D' else 4.4,
            mfc='black' if mk == 'D' else '0.45', mec='black', mew=0.8, zorder=3)
    ax.text(1.30, yi, '%.2f [%.2f, %.2f]' % (est, l, h), va='center', ha='left', fontsize=8)
ax.axvline(1.0, color='0.35', lw=0.8, ls='--', zorder=1)
ax.set_yticks(y); ax.set_yticklabels([f[0] for f in F])
ax.set_xscale('log')
ax.set_xticks([0.4, 0.6, 0.8, 1.0, 1.2])
ax.set_xticklabels(['0.4', '0.6', '0.8', '1.0', '1.2'])
ax.set_xlim(0.36, 1.28)
ax.set_ylim(-0.6, len(F) - 0.4)
ax.set_xlabel('Incidence rate ratio, OHSMS certification (log scale)')
ax.spines['left'].set_visible(False)
ax.tick_params(axis='y', length=0)
fig.subplots_adjust(left=0.335, right=0.735, top=0.97, bottom=0.20)
fig.savefig(OUT + '/fig4_forest_sectors.pdf')
fig.savefig(OUT + '/fig4_forest_sectors.png', dpi=600)
plt.close(fig)
print('\n저장: fig3_shap_importance · fig4_forest_sectors (PDF + 600dpi PNG)')
