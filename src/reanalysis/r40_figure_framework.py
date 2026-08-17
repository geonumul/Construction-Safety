# -*- coding: utf-8 -*-
"""개념 틀(Fig. 1)을 나머지 네 그림과 같은 규격으로 그린다.
지금은 TikZ로 본문에 그려져 조판 시 본문 폰트를 상속한다.
"""
import io, sys, os
sys.path = [p for p in sys.path if 'scratchpad' not in p.replace('\\', '/')]
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

OUT = 'newfigs'; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman'],
    'font.size': 9, 'pdf.fonttype': 42, 'ps.fonttype': 42,
})

fig, ax = plt.subplots(figsize=(6.3, 2.55))     # 160 mm
ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis('off')

BW, BH = 23, 11
def box(x, y, title, sub, fill='white'):
    ax.add_patch(Rectangle((x, y), BW, BH, fill=True, facecolor=fill,
                           edgecolor='black', linewidth=0.8, zorder=2))
    ax.text(x + BW / 2, y + BH * 0.66, title, ha='center', va='center',
            fontsize=9, zorder=3)
    ax.text(x + BW / 2, y + BH * 0.28, sub, ha='center', va='center',
            fontsize=7.5, zorder=3, linespacing=1.25)

Y = 24
box(3,  Y, 'Adoption', 'certificates, committees,\ndocuments')
box(38, Y, 'Implementation', 'what is actually\ndone on site')
box(73, Y, 'Outcomes', 'injury rates')
box(38, 5, 'External audit', 'third-party certification', fill='0.93')

def arrow(x1, y1, x2, y2, style='-|>', dashed=False):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=9, linewidth=0.8, color='black',
                                 linestyle='--' if dashed else '-',
                                 shrinkA=0, shrinkB=0, zorder=1))
arrow(26, Y + BH / 2, 37.4, Y + BH / 2, dashed=True)
arrow(61, Y + BH / 2, 72.4, Y + BH / 2)
arrow(49.5, 16.2, 49.5, Y - 0.4)

ax.text(31.5, Y + BH / 2 + 2.6, 'decoupling', ha='center', fontsize=7.5, style='italic')
ax.text(31.5, Y + BH / 2 - 3.4, 'may be loose', ha='center', fontsize=7.5, style='italic')
ax.text(66.5, Y + BH / 2 + 2.6, 'protection', ha='center', fontsize=7.5, style='italic')
ax.text(51.2, 19.5, 'verifies', ha='left', fontsize=7.5, style='italic')
ax.text(14.5, Y - 2.2, 'what most survey\nindicators measure', ha='center', va='top',
        fontsize=7.5, linespacing=1.25)
ax.text(84.5, Y - 2.2, 'what the survey\nrecords as injuries', ha='center', va='top',
        fontsize=7.5, linespacing=1.25)

fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
fig.savefig(OUT + '/fig1_framework.pdf')
fig.savefig(OUT + '/fig1_framework.png', dpi=600)
plt.close(fig)
print('저장: fig1_framework (PDF + 600dpi PNG)')
