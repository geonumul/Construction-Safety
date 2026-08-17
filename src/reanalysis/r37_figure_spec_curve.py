# -*- coding: utf-8 -*-
"""사양 곡선을 Safety Science 게재본 스타일로 다시 그린다.

맞춘 것 (SS 게재 논문 실측 + Elsevier 저자 가이드)
  폰트     Times New Roman. SS 8편 중 6편의 PDF에 TimesNewRomanPSMT가 들어 있다.
  색       흑백. 실측한 SS 그림 6편 중 5편이 회색계 94% 이상이었다.
  마커     채움 여부로 구분. 색각 이상과 흑백 인쇄 양쪽에서 구분된다.
  축       위·오른쪽 축선 제거. Madsen(2022)의 산점도와 같은 형태.
  격자     없음.
  크기     전체 너비 190 mm. Elsevier 2단 기준.
  저장     벡터 PDF. 가이드가 선 그림에 요구하는 1000 dpi 조건을 해상도 문제 없이 만족한다.
"""
import io, sys, os, csv
sys.path = [p for p in sys.path if 'scratchpad' not in p.replace('\\', '/')]
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import statistics as st

SRC = 'repo/src/reanalysis/outputs/t6_spec_curve_v2_raw.csv'
OUT = 'newfigs'
os.makedirs(OUT, exist_ok=True)

rows = list(csv.DictReader(open(SRC, encoding='utf-8-sig')))
d = sorted(((float(r['IRR']), float(r['p'])) for r in rows), key=lambda x: x[0])
irr = [x[0] for x in d]
pv = [x[1] for x in d]
med = st.median(irr)
n_sig = sum(1 for v in pv if v < 0.05)

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'font.size': 9,
    'axes.labelsize': 9,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'xtick.major.size': 3,
    'ytick.major.size': 3,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,      # 폰트 임베드 (가이드 요구)
    'ps.fonttype': 42,
})

fig, ax = plt.subplots(figsize=(7.48, 3.15))   # 190 mm

x = range(1, len(irr) + 1)
sig = [i for i, p in enumerate(pv) if p < 0.05]
ns = [i for i, p in enumerate(pv) if p >= 0.05]
ax.plot([x[i] for i in sig], [irr[i] for i in sig], 'o',
        ms=4.2, mfc='black', mec='black', mew=0.8, ls='none', zorder=3)
ax.plot([x[i] for i in ns], [irr[i] for i in ns], 'o',
        ms=4.2, mfc='white', mec='black', mew=0.8, ls='none', zorder=3)

ax.axhline(1.0, color='0.35', lw=0.8, ls='--', zorder=1)
ax.axhline(med, color='0.55', lw=0.8, ls=':', zorder=1)

ax.set_xlabel('Model specification, ordered by incidence rate ratio')
ax.set_ylabel('Incidence rate ratio: OHSMS certification')
ax.set_xlim(0, len(irr) + 1)
ax.set_ylim(0.55, 1.05)
ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
ax.set_xticks([1, 5, 10, 15, 20, 25, 30, 32])

ax.annotate('null', xy=(len(irr) + 1.4, 1.0), va='center', ha='left',
            fontsize=8, color='0.35', annotation_clip=False)
ax.annotate('median %.2f' % med, xy=(len(irr) + 1.4, med), va='center', ha='left',
            fontsize=8, color='0.55', annotation_clip=False)
ax.text(0.99, 0.06,
        'Filled: $p$ < 0.05 (%d of %d).  All %d variants lie below the null.'
        % (n_sig, len(irr), len(irr)),
        transform=ax.transAxes, ha='right', va='bottom', fontsize=8)

fig.subplots_adjust(left=0.075, right=0.865, top=0.97, bottom=0.155)
fig.savefig(OUT + '/fig2_spec_curve.pdf')
fig.savefig(OUT + '/fig2_spec_curve.png', dpi=600)
plt.close(fig)

print('데이터 %d개 · 중앙 %.4f · 최소 %.4f · 최대 %.4f · p<0.05 %d'
      % (len(irr), med, min(irr), max(irr), n_sig))
for f in ['fig2_spec_curve.pdf', 'fig2_spec_curve.png']:
    print('  %-24s %7.0f KB' % (f, os.path.getsize(OUT + '/' + f) / 1024))
