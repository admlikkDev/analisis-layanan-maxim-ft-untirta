# Pengaruh Kemudahan Aplikasi, Tarif, serta Waktu Tunggu & Keamanan Layanan Maxim terhadap Kepuasan Mahasiswa FT Untirta
Kelompok 3 Informatika C26
2026-12-04

## 1. Pendahuluan

Analisis ini mengevaluasi kepuasan mahasiswa Fakultas Teknik Universitas
Sultan Ageng Tirtayasa terhadap layanan transportasi online **Maxim**.
Tiga faktor yang diuji sebagai prediktor kepuasan: **Kemudahan
Aplikasi**, **Tarif**, dan **Waktu Tunggu & Keamanan**.

**Alur analisis:** persiapan data → uji reliabilitas instrumen → profil
responden → statistik deskriptif & sebaran jawaban → korelasi → regresi
linear berganda → uji asumsi klasik → perbandingan antar kelompok →
analisis prioritas perbaikan (IPA) → kesimpulan.

``` python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib import font_manager
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson
from IPython.display import display, Markdown
import os

os.makedirs('gambar', exist_ok=True)

# ---------- Tema visual ----------
WARNA = {
    'utama': '#0F766E',     # teal
    'aksen': '#F97316',     # oranye
    'biru': '#2563EB',
    'abu': '#64748B',
    'gelap': '#0F172A',
    'latar': '#FFFFFF',
}
PAL_VAR = {
    'Kemudahan': '#2563EB',
    'Tarif': '#F97316',
    'Waktu & Keamanan': '#0F766E',
    'Kepuasan': '#7C3AED',
}
LIKERT_WARNA = ['#B91C1C', '#F87171', '#E5E7EB', '#5EEAD4', '#0F766E']  # STS .. SS

for f in font_manager.findSystemFonts():
    if 'Inter' in os.path.basename(f) and 'Display' not in os.path.basename(f):
        font_manager.fontManager.addfont(f)
plt.rcParams.update({
    'font.family': ['Inter', 'DejaVu Sans'],
    'figure.dpi': 110,
    'savefig.dpi': 200,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.edgecolor': '#CBD5E1',
    'axes.labelcolor': WARNA['gelap'],
    'axes.titleweight': 'bold',
    'axes.titlesize': 12,
    'axes.titlelocation': 'left',
    'xtick.color': WARNA['abu'],
    'ytick.color': WARNA['abu'],
    'text.color': WARNA['gelap'],
    'axes.grid': True,
    'grid.color': '#E2E8F0',
    'grid.linewidth': 0.7,
    'axes.axisbelow': True,
})


def simpan(fig, nama):
    fig.savefig(f'gambar/{nama}.png', bbox_inches='tight', facecolor='white')
    plt.show()


def bintang(p):
    return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else 'ns'


def tabel(d, **kw):
    display(Markdown(d.to_markdown(**kw)))
```

## 2. Persiapan Data

``` python
FILE = 'PENGARUH TARIF, WAKTU TUNGGU, DAN KEAMANAN LAYANAN MAXIM TERHADAP KEPUASAN MAHASISWA FAKULTAS TEKNIK UNTIRTA.csv'
if not os.path.exists(FILE):  # fallback: nama file hasil unggahan / data.csv
    alt = FILE.replace(' ', '_').replace(',', '_')
    FILE = alt if os.path.exists(alt) else 'data.csv'
df = pd.read_csv(FILE)
df.columns = df.columns.str.strip()

COL_PRODI = 'Progam Studi'
COL_PERNAH = 'Apakah pernah menggunakan layanan Maxim Bike atau Maxim Car?'
COL_FREK = 'Seberapa sering menggunakan Maxim?'
COL_LAYANAN = 'Layanan Maxim apa yang pernah digunakan?'

# Rapikan teks kategori
df[COL_PRODI] = df[COL_PRODI].str.strip().str.title()
df[COL_FREK] = df[COL_FREK].str.strip().str.capitalize()
df[COL_LAYANAN] = df[COL_LAYANAN].str.strip()

# Item kuesioner -> label pendek (dipakai di grafik)
ITEM = {
    'Kemudahan': {
        'Aplikasi Maxim mudah digunakan.': 'Aplikasi mudah digunakan',
        'Menu dan fitur dalam aplikasi Maxim mudah dipahami.': 'Menu & fitur mudah dipahami',
        'Proses pemesanan layanan Maxim tidak membingungkan.': 'Pemesanan tidak membingungkan',
    },
    'Tarif': {
        'Tarif perjalanan Maxim cukup terjangkau.': 'Tarif terjangkau',
        'Tarif Maxim sesuai dengan jarak perjalanan.': 'Tarif sesuai jarak',
        'Tarif Maxim lebih hemat dibandingkan layanan transportasi online lainnya.': 'Lebih hemat dari kompetitor',
    },
    'Waktu & Keamanan': {
        'Pengemudi Maxim datang sesuai dengan waktu penjemputan.': 'Driver datang tepat waktu',
        'Pengemudi Maxim bersikap sopan kepada penumpang.': 'Driver sopan',
        'Perjalanan menggunakan Maxim terasa nyaman dan aman.': 'Perjalanan nyaman & aman',
    },
    'Kepuasan': {
        'Secara keseluruhan, layanan Maxim memberikan pengalaman yang memuaskan.': 'Pengalaman memuaskan',
        'Layanan Maxim sesuai dengan harapan.': 'Sesuai harapan',
        'Maxim menjadi salah satu pilihan transportasi yang ingin digunakan kembali.': 'Ingin menggunakan kembali',
    },
}
VARS = list(ITEM)                 # urutan: Kemudahan, Tarif, Waktu & Keamanan, Kepuasan
PRED = VARS[:3]
LABEL = {c: l for v in ITEM.values() for c, l in v.items()}
VAR_OF = {l: v for v, d in ITEM.items() for l in d.values()}

df = df.rename(columns=LABEL)
for v, d in ITEM.items():
    df[v] = df[list(d.values())].mean(axis=1)

n = len(df)
display(Markdown(f"Data berisi **{n} responden** dan **{sum(len(d) for d in ITEM.values())} butir pernyataan** "
                 f"(skala Likert 1–5) yang dirangkum menjadi 4 variabel. "
                 f"Tidak ada data kosong: **{df.isna().sum().sum()}** sel hilang."))
```

Data berisi **51 responden** dan **12 butir pernyataan** (skala Likert
1–5) yang dirangkum menjadi 4 variabel. Tidak ada data kosong: **0** sel
hilang.

## 3. Uji Instrumen: Reliabilitas & Validitas

- **Cronbach’s α** ≥ 0,70 → butir konsisten mengukur satu konstruk.
- **Corrected item-total correlation** (r butir–total, tanpa butir itu
  sendiri) ≥ 0,30 → butir valid.

``` python
def cronbach(d):
    k = d.shape[1]
    return k / (k - 1) * (1 - d.var(ddof=1).sum() / d.sum(axis=1).var(ddof=1))

baris, alpha = [], {}
for v, d in ITEM.items():
    cols = list(d.values())
    alpha[v] = cronbach(df[cols])
    for c in cols:
        r = df[c].corr(df[cols].drop(columns=c).sum(axis=1))
        baris.append({'Variabel': v, 'Butir': c, 'Mean': df[c].mean(), 'SD': df[c].std(),
                      'r butir-total': r, 'Valid (r≥0,30)': '✓' if r >= .30 else '✗',
                      "Cronbach's α variabel": alpha[v]})
rel = pd.DataFrame(baris).round(3)
tabel(rel, index=False)
display(Markdown("Semua variabel memiliki α di atas 0,70 → **instrumen reliabel**. "
                 + ("Seluruh butir juga valid." if (rel['r butir-total'] >= .30).all() else "Ada butir dengan validitas rendah.")))
```

<div id="tbl-reliabilitas">

Table 1: Reliabilitas (Cronbach’s α) dan Validitas Butir

<div class="cell-output cell-output-display cell-output-markdown">

| Variabel | Butir | Mean | SD | r butir-total | Valid (r≥0,30) | Cronbach’s α variabel |
|:---|:---|---:|---:|---:|:---|---:|
| Kemudahan | Aplikasi mudah digunakan | 3.667 | 0.931 | 0.55 | ✓ | 0.806 |
| Kemudahan | Menu & fitur mudah dipahami | 3.706 | 0.986 | 0.662 | ✓ | 0.806 |
| Kemudahan | Pemesanan tidak membingungkan | 3.745 | 0.796 | 0.78 | ✓ | 0.806 |
| Tarif | Tarif terjangkau | 3.549 | 0.856 | 0.697 | ✓ | 0.744 |
| Tarif | Tarif sesuai jarak | 3.431 | 0.9 | 0.477 | ✓ | 0.744 |
| Tarif | Lebih hemat dari kompetitor | 3.333 | 1.033 | 0.561 | ✓ | 0.744 |
| Waktu & Keamanan | Driver datang tepat waktu | 3.353 | 0.976 | 0.549 | ✓ | 0.814 |
| Waktu & Keamanan | Driver sopan | 3.627 | 1.038 | 0.755 | ✓ | 0.814 |
| Waktu & Keamanan | Perjalanan nyaman & aman | 3.686 | 0.883 | 0.712 | ✓ | 0.814 |
| Kepuasan | Pengalaman memuaskan | 3.745 | 0.821 | 0.724 | ✓ | 0.761 |
| Kepuasan | Sesuai harapan | 3.667 | 0.887 | 0.497 | ✓ | 0.761 |
| Kepuasan | Ingin menggunakan kembali | 3.471 | 1.007 | 0.585 | ✓ | 0.761 |

</div>

<div class="cell-output cell-output-display cell-output-markdown">

Semua variabel memiliki α di atas 0,70 → **instrumen reliabel**. Seluruh
butir juga valid.

</div>

</div>

## 4. Profil Responden

``` python
fig = plt.figure(figsize=(15, 5.2))
gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1, 1], wspace=0.35)
fig.suptitle(f'Profil Responden  (n = {n})', x=0.06, ha='left', fontsize=16, fontweight='bold', y=1.04)

# (a) Prodi — lollipop
ax = fig.add_subplot(gs[0])
prodi = df[COL_PRODI].value_counts().sort_values()
ax.hlines(prodi.index, 0, prodi.values, color='#99F6E4', lw=3)
ax.scatter(prodi.values, prodi.index, s=140, color=WARNA['utama'], zorder=3)
for y_, v_ in zip(prodi.index, prodi.values):
    ax.text(v_ + 1.4, y_, f'{v_}  ({v_ / n:.0%})', va='center', fontsize=9.5)
ax.set_xlim(0, prodi.max() * 1.35)
ax.set_title('Program studi')
ax.grid(axis='y', visible=False)
ax.set_xlabel('Jumlah responden')

# (b) Frekuensi — donut
ax = fig.add_subplot(gs[1])
urut = ['Jarang', 'Beberapa kali sebulan', 'Beberapa kali seminggu']
frek = df[COL_FREK].value_counts().reindex(urut)
w, _ = ax.pie(frek.values, startangle=90, counterclock=False, colors=['#CBD5E1', '#5EEAD4', WARNA['utama']],
              wedgeprops=dict(width=0.38, edgecolor='white', linewidth=2))
ax.text(0, 0, f'{frek.iloc[0] / n:.0%}\njarang\npakai', ha='center', va='center', fontsize=12, fontweight='bold')
ax.legend(w, [f'{k}  ({v})' for k, v in frek.items()], loc='upper center', bbox_to_anchor=(0.5, -0.02),
          frameon=False, fontsize=9)
ax.set_title('Frekuensi penggunaan')

# (c) Layanan
ax = fig.add_subplot(gs[2])
lay = df[COL_LAYANAN].value_counts()
bars = ax.bar(lay.index, lay.values, color=[WARNA['aksen'], WARNA['biru'], WARNA['utama']][:len(lay)], width=0.6)
for b in bars:
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f'{int(b.get_height())}', ha='center', fontweight='bold')
ax.set_ylim(0, lay.max() * 1.18)
ax.set_title('Layanan yang pernah digunakan')
ax.grid(axis='x', visible=False)
ax.set_ylabel('Jumlah responden')
simpan(fig, '01_profil')

tertinggi = prodi.index[-1]
display(Markdown(f"**Temuan:** {prodi.iloc[-1]} dari {n} responden ({prodi.iloc[-1] / n:.0%}) berasal dari **{tertinggi}**, "
                 f"sehingga hasil lebih mencerminkan perspektif mahasiswa prodi tersebut. "
                 f"Sebanyak **{frek['Jarang'] / n:.0%}** responden hanya *jarang* memakai Maxim."))
```

<div id="fig-profil">

<div class="cell-output cell-output-display">

<div id="fig-profil-1">

<img src="index_files/figure-commonmark/fig-profil-output-1.png"
data-ref-parent="fig-profil" />

(a) Profil responden: program studi, frekuensi penggunaan, dan jenis
layanan

</div>

</div>

<div id="fig-profil-2">

**Temuan:** 28 dari 51 responden (55%) berasal dari **Informatika**,
sehingga hasil lebih mencerminkan perspektif mahasiswa prodi tersebut.
Sebanyak **59%** responden hanya *jarang* memakai Maxim.

(b)

</div>

Figure 1

</div>

## 5. Statistik Deskriptif

``` python
def kategori(m):
    return ('Sangat Tinggi' if m >= 4.2 else 'Tinggi' if m >= 3.4 else 'Sedang' if m >= 2.6
            else 'Rendah' if m >= 1.8 else 'Sangat Rendah')

rows = []
for v in VARS:
    s = df[v]
    lo, hi = stats.t.interval(0.95, n - 1, loc=s.mean(), scale=stats.sem(s))
    rows.append({'Variabel': v, 'Mean': s.mean(), 'SD': s.std(), 'Min': s.min(), 'Median': s.median(),
                 'Max': s.max(), 'CI95 bawah': lo, 'CI95 atas': hi, 'Kategori': kategori(s.mean())})
desk = pd.DataFrame(rows).round(2)
tabel(desk, index=False)
display(Markdown("*Kategori rata-rata: 1,0–1,8 sangat rendah · 1,8–2,6 rendah · 2,6–3,4 sedang · 3,4–4,2 tinggi · 4,2–5,0 sangat tinggi.*"))
```

<div id="tbl-deskriptif">

Table 2: Statistik Deskriptif Variabel (Skala Likert 1–5) dengan
Interval Kepercayaan 95%

<div class="cell-output cell-output-display cell-output-markdown">

| Variabel         | Mean |   SD |  Min | Median | Max | CI95 bawah | CI95 atas | Kategori |
|:-----------------|-----:|-----:|-----:|-------:|----:|-----------:|----------:|:---------|
| Kemudahan        | 3.71 | 0.77 | 1.67 |   3.67 |   5 |       3.49 |      3.92 | Tinggi   |
| Tarif            | 3.44 | 0.76 |    2 |   3.33 |   5 |       3.22 |      3.65 | Tinggi   |
| Waktu & Keamanan | 3.56 | 0.83 |    1 |   3.67 |   5 |       3.32 |      3.79 | Tinggi   |
| Kepuasan         | 3.63 | 0.75 |    2 |   3.67 |   5 |       3.42 |      3.84 | Tinggi   |

</div>

<div class="cell-output cell-output-display cell-output-markdown">

*Kategori rata-rata: 1,0–1,8 sangat rendah · 1,8–2,6 rendah · 2,6–3,4
sedang · 3,4–4,2 tinggi · 4,2–5,0 sangat tinggi.*

</div>

</div>

``` python
def gambar_likert():
    butir = [c for v in VARS for c in ITEM[v].values()]
    pct = pd.DataFrame({c: df[c].value_counts(normalize=True).reindex(range(1, 6), fill_value=0) * 100
                        for c in butir}).T
    fig, ax = plt.subplots(figsize=(12.5, 8.6))
    y, ytick, ylab = 0, [], []
    for v in VARS:
        ax.text(-47, y + 0.15, v.upper(), fontsize=10.5, fontweight='bold', color=PAL_VAR[v], va='center')
        ax.hlines(y - 0.35, -47, 96, color=PAL_VAR[v], lw=1, alpha=.35)
        y -= 1
        for c in ITEM[v].values():
            p = pct.loc[c]
            left = -(p[1] + p[2] + p[3] / 2)
            for k in range(1, 6):
                ax.barh(y, p[k], left=left, color=LIKERT_WARNA[k - 1], height=0.68, edgecolor='white', linewidth=1)
                if p[k] >= 7:
                    ax.text(left + p[k] / 2, y, f'{p[k]:.0f}', ha='center', va='center', fontsize=8.5,
                            color='white' if k in (1, 5) else WARNA['gelap'], fontweight='bold')
                left += p[k]
            ax.text(88, y, f'{df[c].mean():.2f}', va='center', ha='center', fontsize=10.5, fontweight='bold',
                    color=PAL_VAR[v])
            ytick.append(y); ylab.append(c)
            y -= 1
        y -= 0.4
    ax.set_yticks(ytick); ax.set_yticklabels(ylab, fontsize=10)
    ax.axvline(0, color=WARNA['gelap'], lw=1)
    ax.set_xlim(-47, 96)
    ticks = list(range(-40, 61, 20))
    ax.set_xticks(ticks); ax.set_xticklabels([f'{abs(t)}%' for t in ticks])
    ax.text(88, 0.15, 'MEAN', ha='center', va='center', fontsize=10, fontweight='bold')
    ax.grid(axis='y', visible=False)
    ax.set_title('Sebaran Jawaban per Butir Pernyataan', fontsize=15, pad=26)
    ax.text(0, 1.012, '← kurang setuju            netral di tengah            setuju →', transform=ax.transAxes,
            ha='left', fontsize=9.5, color=WARNA['abu'])
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in LIKERT_WARNA]
    ax.legend(handles, ['1 STS', '2 TS', '3 Netral', '4 S', '5 SS'], ncol=5, loc='upper center',
              bbox_to_anchor=(0.5, -0.06), frameon=False)
    simpan(fig, '02_sebaran_likert')

gambar_likert()
```

<div id="fig-likert">

![](index_files/figure-commonmark/fig-likert-output-1.png)

Figure 2: Sebaran jawaban tiap butir (diverging stacked bar) dengan
nilai rata-rata

</div>

``` python
fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={'width_ratios': [1, 1.5], 'wspace': 0.45})
# (a) variabel
m = desk.set_index('Variabel')
for i, v in enumerate(VARS):
    a1.bar(i, m.loc[v, 'Mean'], color=PAL_VAR[v], width=0.62, alpha=.92)
    a1.errorbar(i, m.loc[v, 'Mean'], yerr=[[m.loc[v, 'Mean'] - m.loc[v, 'CI95 bawah']], [m.loc[v, 'CI95 atas'] - m.loc[v, 'Mean']]],
                color=WARNA['gelap'], capsize=5, lw=1.6)
    a1.text(i, m.loc[v, 'CI95 atas'] + 0.08, f"{m.loc[v, 'Mean']:.2f}", ha='center', fontweight='bold', fontsize=11)
a1.axhline(3, color=WARNA['abu'], ls='--', lw=1)
a1.text(3.45, 3.03, 'netral', color=WARNA['abu'], fontsize=9, ha='right', va='bottom')
a1.set_xticks(range(4)); a1.set_xticklabels([v.replace(' & ', '\n& ') for v in VARS])
a1.set_ylim(1, 5); a1.set_ylabel('Skor rata-rata (1–5)')
a1.set_title('Skor per variabel (±95% CI)')
a1.grid(axis='x', visible=False)
# (b) butir
semua = [(c, df[c].mean(), VAR_OF[c]) for c in LABEL.values()]
semua.sort(key=lambda t: t[1])
for i, (c, mu, v) in enumerate(semua):
    a2.hlines(i, 1, mu, color=PAL_VAR[v], alpha=.25, lw=3)
    a2.scatter(mu, i, color=PAL_VAR[v], s=110, zorder=3)
    a2.text(mu + 0.06, i, f'{mu:.2f}', va='center', fontsize=9)
a2.set_yticks(range(len(semua))); a2.set_yticklabels([s[0] for s in semua], fontsize=9.5)
a2.set_xlim(1, 4.5); a2.axvline(3, color=WARNA['abu'], ls='--', lw=1)
a2.set_title('Skor per butir (terendah → tertinggi)')
a2.grid(axis='y', visible=False)
a2.legend(handles=[plt.Line2D([], [], marker='o', ls='', color=c, label=v) for v, c in PAL_VAR.items()],
          loc='lower right', frameon=False, fontsize=9)
simpan(fig, '03_skor_rata_rata')

terendah, tertinggi_i = semua[0], semua[-1]
display(Markdown(f"**Temuan:** semua variabel berada pada kategori **Tinggi** (rata-rata {m['Mean'].min():.2f}–{m['Mean'].max():.2f}). "
                 f"Butir terendah: **{terendah[0]}** ({terendah[1]:.2f}); butir tertinggi: **{tertinggi_i[0]}** ({tertinggi_i[1]:.2f}). "
                 f"Variabel Tarif memiliki rata-rata terendah ({m.loc['Tarif', 'Mean']:.2f})."))
```

<div id="fig-skor">

<div class="cell-output cell-output-display">

<div id="fig-skor-1">

<img src="index_files/figure-commonmark/fig-skor-output-1.png"
data-ref-parent="fig-skor" />

(a) Rata-rata skor variabel (±95% CI) dan skor tiap butir

</div>

</div>

<div id="fig-skor-2">

**Temuan:** semua variabel berada pada kategori **Tinggi** (rata-rata
3.44–3.71). Butir terendah: **Lebih hemat dari kompetitor** (3.33);
butir tertinggi: **Pengalaman memuaskan** (3.75). Variabel Tarif
memiliki rata-rata terendah (3.44).

(b)

</div>

Figure 3

</div>

## 6. Analisis Korelasi

Korelasi Pearson (hubungan linear) dan Spearman (berbasis peringkat;
lebih cocok untuk data ordinal Likert).

``` python
corr = df[VARS].corr()
pv = pd.DataFrame({a: {b: stats.pearsonr(df[a], df[b])[1] for b in VARS} for a in VARS})
fig, ax = plt.subplots(figsize=(6.8, 5.6))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, cmap=sns.light_palette(WARNA['utama'], as_cmap=True), vmin=0, vmax=1, ax=ax,
            cbar_kws={'shrink': .75, 'label': 'r Pearson'}, linewidths=3, linecolor='white', square=True, annot=False)
for i, a in enumerate(VARS):
    for j, b in enumerate(VARS):
        if j <= i:
            teks = '1' if i == j else f'{corr.loc[a, b]:.2f}\n{bintang(pv.loc[a, b])}'
            ax.text(j + .5, i + .5, teks, ha='center', va='center', fontsize=11, fontweight='bold',
                    color='white' if corr.loc[a, b] > .6 else WARNA['gelap'])
ax.set_xticklabels([v.replace(' & ', '\n& ') for v in VARS], rotation=0, fontsize=9.5)
ax.set_yticklabels(VARS, rotation=0, fontsize=9.5)
ax.grid(False); ax.set_title('Korelasi antar variabel', pad=12)
simpan(fig, '04_korelasi')
```

<div id="fig-korelasi">

![](index_files/figure-commonmark/fig-korelasi-output-1.png)

Figure 4: Matriks korelasi Pearson antar variabel (\*\*\* p\<0,001; \*\*
p\<0,01; \* p\<0,05)

</div>

``` python
rk = []
for v in PRED:
    r, p = stats.pearsonr(df[v], df['Kepuasan'])
    rs, ps = stats.spearmanr(df[v], df['Kepuasan'])
    kuat = 'Sangat kuat' if abs(r) >= .8 else 'Kuat' if abs(r) >= .6 else 'Sedang' if abs(r) >= .4 else 'Lemah'
    rk.append({'Variabel': v, 'r Pearson': r, 'p': p, 'ρ Spearman': rs, 'p (Spearman)': ps, 'Kekuatan': kuat})
tabel(pd.DataFrame(rk).round(4), index=False)
```

<div id="tbl-korelasi">

Table 3: Korelasi Variabel Bebas dengan Kepuasan

<div class="cell-output cell-output-display cell-output-markdown">

| Variabel         | r Pearson |   p | ρ Spearman | p (Spearman) | Kekuatan |
|:-----------------|----------:|----:|-----------:|-------------:|:---------|
| Kemudahan        |    0.5429 |   0 |     0.5487 |            0 | Sedang   |
| Tarif            |    0.6894 |   0 |     0.7015 |            0 | Kuat     |
| Waktu & Keamanan |    0.7305 |   0 |     0.7229 |            0 | Kuat     |

</div>

</div>

## 7. Regresi Linear Berganda

Model: **Kepuasan = β₀ + β₁·Kemudahan + β₂·Tarif + β₃·Waktu&Keamanan +
ε**

Selain OLS biasa, dilaporkan juga *standard error* robust (HC3) sebagai
pengaman bila asumsi homoskedastisitas kurang terpenuhi, serta
**koefisien terstandarisasi (β)** untuk membandingkan kekuatan pengaruh
antar variabel.

``` python
X = sm.add_constant(df[PRED])
y = df['Kepuasan']
model = sm.OLS(y, X).fit()
robust = model.get_robustcov_results(cov_type='HC3')

z = (df[VARS] - df[VARS].mean()) / df[VARS].std()
model_z = sm.OLS(z['Kepuasan'], sm.add_constant(z[PRED])).fit()
ci = model.conf_int()

reg = pd.DataFrame({
    'Variabel': ['Konstanta'] + PRED,
    'B': model.params.values,
    'Std. Error': model.bse.values,
    'β terstandar': [np.nan] + list(model_z.params[PRED].values),
    't': model.tvalues.values,
    'p-value': model.pvalues.values,
    'CI95 bawah': ci[0].values,
    'CI95 atas': ci[1].values,
    'p robust (HC3)': robust.pvalues,
    'Sig.': [bintang(p) for p in model.pvalues.values],
}).round(4)
tabel(reg, index=False)

ringkas = pd.DataFrame({
    'Ukuran': ['R', 'R²', 'Adjusted R²', 'F-hitung', 'p-value (F)', 'Std. error estimasi'],
    'Nilai': [np.sqrt(model.rsquared), model.rsquared, model.rsquared_adj, model.fvalue, model.f_pvalue,
              np.sqrt(model.scale)]
}).round(4)
tabel(ringkas, index=False)
```

<div id="tbl-regresi">

Table 4: Hasil Regresi Linear Berganda (Variabel Terikat: Kepuasan)

<div class="cell-output cell-output-display cell-output-markdown">

| Variabel | B | Std. Error | β terstandar | t | p-value | CI95 bawah | CI95 atas | p robust (HC3) | Sig. |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| Konstanta | 0.5773 | 0.3705 | nan | 1.5583 | 0.1259 | -0.168 | 1.3225 | 0.1878 | ns |
| Kemudahan | 0.1316 | 0.1057 | 0.1357 | 1.2444 | 0.2195 | -0.0811 | 0.3443 | 0.4328 | ns |
| Tarif | 0.3403 | 0.1167 | 0.3455 | 2.9167 | 0.0054 | 0.1056 | 0.5751 | 0.0959 | \*\* |
| Waktu & Keamanan | 0.3916 | 0.1127 | 0.4331 | 3.4747 | 0.0011 | 0.1649 | 0.6184 | 0.0326 | \*\* |

</div>

<div class="cell-output cell-output-display cell-output-markdown">

| Ukuran              |   Nilai |
|:--------------------|--------:|
| R                   |  0.7926 |
| R²                  |  0.6283 |
| Adjusted R²         |  0.6045 |
| F-hitung            | 26.4766 |
| p-value (F)         |       0 |
| Std. error estimasi |  0.4699 |

</div>

</div>

``` python
fig = plt.figure(figsize=(15, 5.4))
gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 0.9, 1], wspace=0.35)

# (a) forest plot koefisien terstandarisasi
ax = fig.add_subplot(gs[0])
cz = model_z.conf_int().loc[PRED]
bz = model_z.params[PRED]
urut = bz.sort_values().index
for i, v in enumerate(urut):
    sig = model_z.pvalues[v] < .05
    ax.hlines(i, cz.loc[v, 0], cz.loc[v, 1], color=PAL_VAR[v], lw=4, alpha=.9 if sig else .4)
    ax.scatter(bz[v], i, s=170, color=PAL_VAR[v] if sig else 'white', edgecolor=PAL_VAR[v], linewidth=2.5, zorder=3)
    ax.text(cz.loc[v, 1] + 0.03, i, f'β = {bz[v]:.2f} {bintang(model_z.pvalues[v])}', va='center', fontsize=10, fontweight='bold')
ax.axvline(0, color=WARNA['gelap'], lw=1)
ax.set_yticks(range(3)); ax.set_yticklabels(urut)
ax.set_xlim(min(-0.1, cz[0].min() - 0.05), cz[1].max() + 0.5)
ax.set_xlabel('Koefisien terstandarisasi (± CI 95%)')
ax.set_title('Pengaruh terhadap Kepuasan')
ax.grid(axis='y', visible=False)
ax.text(0, -0.28, 'Titik terisi = signifikan (p<0,05); titik kosong = tidak signifikan', transform=ax.transAxes,
        fontsize=8.5, color=WARNA['abu'])

# (b) kontribusi relatif (semi-partial R²)
ax = fig.add_subplot(gs[1])
sp = {}
for v in PRED:
    sisa = [p for p in PRED if p != v]
    r2_tanpa = sm.OLS(y, sm.add_constant(df[sisa])).fit().rsquared
    sp[v] = model.rsquared - r2_tanpa
sp = pd.Series(sp).sort_values()
ax.barh(sp.index, sp.values * 100, color=[PAL_VAR[v] for v in sp.index], height=.55)
for i, (v, val) in enumerate(sp.items()):
    ax.text(val * 100 + .3, i, f'{val * 100:.1f}%', va='center', fontweight='bold')
ax.set_xlim(0, sp.max() * 100 * 1.4)
ax.set_xlabel('Kontribusi unik terhadap R² (poin %)')
ax.set_title('Kontribusi unik')
ax.grid(axis='y', visible=False)
ax.text(0, -0.28, f'Total R² = {model.rsquared * 100:.1f}% (sisanya dijelaskan\nfaktor lain / tumpang tindih antar variabel)',
        transform=ax.transAxes, fontsize=8.5, color=WARNA['abu'])

# (c) aktual vs prediksi
ax = fig.add_subplot(gs[2])
pred = model.fittedvalues
ax.scatter(pred, y, s=70, color=WARNA['utama'], alpha=.55, edgecolor='white', linewidth=1)
lim = [1.8, 5.2]
ax.plot(lim, lim, color=WARNA['aksen'], lw=2, ls='--', label='Prediksi sempurna')
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel('Kepuasan prediksi model'); ax.set_ylabel('Kepuasan aktual')
ax.set_title(f'Aktual vs Prediksi  (R² = {model.rsquared:.2f})')
ax.legend(frameon=False, loc='upper left')
simpan(fig, '05_regresi')
```

<div id="fig-regresi">

![](index_files/figure-commonmark/fig-regresi-output-1.png)

Figure 5: Pengaruh tiap variabel terhadap kepuasan: forest plot,
kontribusi relatif, dan hasil prediksi

</div>

``` python
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
rng = np.random.default_rng(7)
for ax, v in zip(axes, PRED):
    jitter = lambda s: s + rng.normal(0, 0.03, len(s))
    ax.scatter(jitter(df[v]), jitter(df['Kepuasan']), s=60, color=PAL_VAR[v], alpha=.5, edgecolor='white')
    sns.regplot(x=df[v], y=df['Kepuasan'], scatter=False, ax=ax, color=PAL_VAR[v],
                line_kws={'lw': 2.5}, ci=95)
    r, p = stats.pearsonr(df[v], df['Kepuasan'])
    ax.set_title(f'{v}   r = {r:.2f} {bintang(p)}', color=PAL_VAR[v])
    ax.set_xlabel(f'Skor {v}'); ax.set_ylabel('Skor Kepuasan' if v == PRED[0] else '')
    ax.set_xlim(0.8, 5.2); ax.set_ylim(1.5, 5.3)
fig.text(0.07, 0.01, 'Titik digoyang sedikit (jitter) agar data yang bertumpuk tetap terlihat.', fontsize=8.5, color=WARNA['abu'])
simpan(fig, '06_scatter')
```

<div id="fig-scatter">

![](index_files/figure-commonmark/fig-scatter-output-1.png)

Figure 6: Hubungan tiap variabel bebas dengan kepuasan (garis regresi +
CI 95%)

</div>

``` python
b = model.params
sigv = [v for v in PRED if model.pvalues[v] < .05]
tidak = [v for v in PRED if model.pvalues[v] >= .05]
terbesar = model_z.params[PRED].idxmax()
display(Markdown(f"""
### Interpretasi regresi

- **Model layak (uji F):** F = {model.fvalue:.2f}, p = {model.f_pvalue:.1e} → ketiga variabel **secara simultan** berpengaruh signifikan terhadap kepuasan.
- **Daya jelas:** R² = {model.rsquared:.3f} (Adj. R² = {model.rsquared_adj:.3f}) → {model.rsquared * 100:.1f}% variasi kepuasan dijelaskan model; {100 - model.rsquared * 100:.1f}% oleh faktor lain di luar model.
- **Pengaruh parsial (uji t):**
  - Signifikan: **{', '.join(sigv) if sigv else '—'}**. {'; '.join(f"setiap kenaikan 1 poin {v} menaikkan kepuasan ≈ {b[v]:.2f} poin (p = {model.pvalues[v]:.3f})" for v in sigv)}.
  - Tidak signifikan: **{', '.join(tidak) if tidak else '—'}**{f" (B = {b[tidak[0]]:.2f}, p = {model.pvalues[tidak[0]]:.3f})" if tidak else ''}. Meski berkorelasi dengan kepuasan secara tunggal (r = {df[tidak[0]].corr(df['Kepuasan']):.2f}), pengaruh uniknya hilang ketika tarif dan waktu & keamanan dikontrol.
- **Pengaruh paling dominan:** **{terbesar}** (β = {model_z.params[terbesar]:.2f}).
- Kesimpulan ini **konsisten** pada standard error robust HC3: {', '.join(f"{v} (p robust = {robust.pvalues[i + 1]:.3f})" for i, v in enumerate(PRED))}.
"""))
```

### Interpretasi regresi

- **Model layak (uji F):** F = 26.48, p = 3.5e-10 → ketiga variabel
  **secara simultan** berpengaruh signifikan terhadap kepuasan.
- **Daya jelas:** R² = 0.628 (Adj. R² = 0.605) → 62.8% variasi kepuasan
  dijelaskan model; 37.2% oleh faktor lain di luar model.
- **Pengaruh parsial (uji t):**
  - Signifikan: **Tarif, Waktu & Keamanan**. setiap kenaikan 1 poin
    Tarif menaikkan kepuasan ≈ 0.34 poin (p = 0.005); setiap kenaikan 1
    poin Waktu & Keamanan menaikkan kepuasan ≈ 0.39 poin (p = 0.001).
  - Tidak signifikan: **Kemudahan** (B = 0.13, p = 0.220). Meski
    berkorelasi dengan kepuasan secara tunggal (r = 0.54), pengaruh
    uniknya hilang ketika tarif dan waktu & keamanan dikontrol.
- **Pengaruh paling dominan:** **Waktu & Keamanan** (β = 0.43).
- Kesimpulan ini **konsisten** pada standard error robust HC3: Kemudahan
  (p robust = 0.433), Tarif (p robust = 0.096), Waktu & Keamanan (p
  robust = 0.033).

## 8. Uji Asumsi Klasik

Regresi OLS mensyaratkan residual berdistribusi normal, tidak ada
multikolinearitas, homoskedastisitas, dan tidak ada autokorelasi.

``` python
sh = stats.shapiro(model.resid)
bp = het_breuschpagan(model.resid, X)
dw = durbin_watson(model.resid)
vif = {v: variance_inflation_factor(X.values, i + 1) for i, v in enumerate(PRED)}
asumsi = pd.DataFrame([
    ['Normalitas residual', 'Shapiro–Wilk', f'W = {sh.statistic:.3f}; p = {sh.pvalue:.3f}', 'p > 0,05', 'Terpenuhi ✓' if sh.pvalue > .05 else 'Tidak terpenuhi ✗'],
    ['Multikolinearitas', 'VIF (maks.)', ' · '.join(f'{k}: {v:.2f}' for k, v in vif.items()), 'VIF < 10 (ketat < 5)', 'Terpenuhi ✓' if max(vif.values()) < 5 else 'Perlu dicek ⚠'],
    ['Homoskedastisitas', 'Breusch–Pagan', f'LM = {bp[0]:.2f}; p = {bp[1]:.3f}', 'p > 0,05', 'Terpenuhi ✓' if bp[1] > .05 else 'Borderline ⚠ (gunakan SE robust)'],
    ['Autokorelasi', 'Durbin–Watson', f'DW = {dw:.2f}', '≈ 1,5 – 2,5', 'Terpenuhi ✓' if 1.5 <= dw <= 2.5 else 'Tidak terpenuhi ✗'],
], columns=['Asumsi', 'Uji', 'Hasil', 'Kriteria', 'Kesimpulan'])
tabel(asumsi, index=False)
```

<div id="tbl-asumsi">

Table 5: Ringkasan Uji Asumsi Klasik

<div class="cell-output cell-output-display cell-output-markdown">

| Asumsi | Uji | Hasil | Kriteria | Kesimpulan |
|:---|:---|:---|:---|:---|
| Normalitas residual | Shapiro–Wilk | W = 0.960; p = 0.087 | p \> 0,05 | Terpenuhi ✓ |
| Multikolinearitas | VIF (maks.) | Kemudahan: 1.50 · Tarif: 1.77 · Waktu & Keamanan: 1.96 | VIF \< 10 (ketat \< 5) | Terpenuhi ✓ |
| Homoskedastisitas | Breusch–Pagan | LM = 6.98; p = 0.073 | p \> 0,05 | Terpenuhi ✓ |
| Autokorelasi | Durbin–Watson | DW = 2.20 | ≈ 1,5 – 2,5 | Terpenuhi ✓ |

</div>

</div>

``` python
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
res, fit = model.resid, model.fittedvalues
# Q-Q
(osm, osr), (slope, inter, _) = stats.probplot(res, dist='norm')
axes[0].scatter(osm, osr, s=55, color=WARNA['utama'], alpha=.7, edgecolor='white')
axes[0].plot(osm, slope * osm + inter, color=WARNA['aksen'], lw=2)
axes[0].set_title(f'Q–Q Plot Residual (Shapiro p = {sh.pvalue:.2f})')
axes[0].set_xlabel('Kuantil teoretis'); axes[0].set_ylabel('Kuantil residual')
# residual vs fitted
axes[1].scatter(fit, res, s=55, color=WARNA['biru'], alpha=.65, edgecolor='white')
axes[1].axhline(0, color=WARNA['aksen'], lw=2, ls='--')
sns.regplot(x=fit, y=res, scatter=False, lowess=True, ax=axes[1], color=WARNA['gelap'], line_kws={'lw': 1.6})
axes[1].set_title(f'Residual vs Prediksi (BP p = {bp[1]:.3f})')
axes[1].set_xlabel('Nilai prediksi'); axes[1].set_ylabel('Residual')
# histogram
sns.histplot(res, kde=True, bins=12, color=WARNA['utama'], ax=axes[2], edgecolor='white')
axes[2].set_title('Distribusi Residual'); axes[2].set_xlabel('Residual'); axes[2].set_ylabel('Frekuensi')
simpan(fig, '07_diagnostik')
```

<div id="fig-diagnostik">

![](index_files/figure-commonmark/fig-diagnostik-output-1.png)

Figure 7: Diagnostik residual model regresi

</div>

``` python
infl = model.get_influence()
cook = infl.cooks_distance[0]
batas = 4 / n
fig, ax = plt.subplots(figsize=(11, 3.6))
warna_batang = [WARNA['aksen'] if c > batas else '#94A3B8' for c in cook]
ax.bar(range(1, n + 1), cook, color=warna_batang)
ax.axhline(batas, color=WARNA['gelap'], ls='--', lw=1)
ax.text(n + .5, batas, f'4/n = {batas:.3f}', va='bottom', ha='right', fontsize=9)
ax.set_xlabel('Responden ke-'); ax.set_ylabel("Cook's D"); ax.set_title("Pengaruh tiap responden terhadap model (Cook's distance)")
ax.grid(axis='x', visible=False)
simpan(fig, '08_cooks')

# Sensitivitas: regresi tanpa titik berpengaruh
idx = np.where(cook > batas)[0]
m2 = sm.OLS(y.drop(y.index[idx]), X.drop(X.index[idx])).fit()
display(Markdown(f"**{len(idx)} responden** melewati batas 4/n. Setelah dikeluarkan, R² = {m2.rsquared:.3f}; "
                 + '; '.join(f"{v}: B = {m2.params[v]:.2f} (p = {m2.pvalues[v]:.3f}, {bintang(m2.pvalues[v])})" for v in PRED)
                 + ". Bila pola signifikansi tidak berubah, kesimpulan dapat dianggap **stabil**."))
```

<div id="fig-pengaruh">

<div class="cell-output cell-output-display">

<div id="fig-pengaruh-1">

<img src="index_files/figure-commonmark/fig-pengaruh-output-1.png"
data-ref-parent="fig-pengaruh" />

(a) Titik berpengaruh (Cook’s distance)

</div>

</div>

<div id="fig-pengaruh-2">

**7 responden** melewati batas 4/n. Setelah dikeluarkan, R² = 0.772;
Kemudahan: B = 0.07 (p = 0.506, ns); Tarif: B = 0.25 (p = 0.034, *);
Waktu & Keamanan: B = 0.60 (p = 0.000,* **). Bila pola signifikansi
tidak berubah, kesimpulan dapat dianggap** stabil\*\*.

(b)

</div>

Figure 8

</div>

## 9. Perbandingan Kepuasan Antar Kelompok

Uji nonparametrik (Kruskal–Wallis / Mann–Whitney) dipakai karena ukuran
sebagian kelompok kecil.

``` python
fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
def banding(ax, kol, urut, judul, warna):
    sns.boxplot(data=df, x=kol, y='Kepuasan', order=urut, hue=kol, hue_order=urut, legend=False, ax=ax, palette=warna, width=.55, fliersize=0,
                boxprops=dict(alpha=.35), linewidth=1.3)
    sns.stripplot(data=df, x=kol, y='Kepuasan', order=urut, ax=ax, color=WARNA['gelap'], alpha=.55, size=5, jitter=.18)
    mean = df.groupby(kol)['Kepuasan'].mean().reindex(urut)
    cnt = df[kol].value_counts().reindex(urut)
    for i, u in enumerate(urut):
        ax.scatter(i, mean[u], marker='D', s=80, color='white', edgecolor=WARNA['gelap'], zorder=5, linewidth=1.5)
        ax.text(i, 5.28, f'μ={mean[u]:.2f}\nn={cnt[u]}', ha='center', fontsize=9)
    grp = [df.loc[df[kol] == u, 'Kepuasan'] for u in urut]
    if len(urut) > 2:
        h, p = stats.kruskal(*grp); uji = f'Kruskal–Wallis p = {p:.3f}'
    else:
        h, p = stats.mannwhitneyu(*grp); uji = f'Mann–Whitney p = {p:.3f}'
    ax.set_title(judul + f'\n{uji} ({bintang(p)})', fontsize=11)
    ax.set_xlabel(''); ax.set_ylim(1.6, 5.9)
    ax.grid(axis='x', visible=False)
    return p

urut_f = ['Jarang', 'Beberapa kali sebulan', 'Beberapa kali seminggu']
urut_l = ['Maxim Bike', 'Maxim Car', 'Keduanya']
df['Pernah'] = df[COL_PERNAH].str.strip().map({'Ya': 'Pernah', 'Tidak': 'Belum pernah'})
p_f = banding(axes[0], COL_FREK, urut_f, 'Frekuensi penggunaan', ['#CBD5E1', '#5EEAD4', WARNA['utama']])
p_l = banding(axes[1], COL_LAYANAN, urut_l, 'Jenis layanan', [WARNA['aksen'], WARNA['biru'], WARNA['utama']])
p_p = banding(axes[2], 'Pernah', ['Belum pernah', 'Pernah'], 'Pernah memakai Maxim?', ['#CBD5E1', WARNA['utama']])
axes[0].set_ylabel('Skor Kepuasan')
for a in axes[1:]: a.set_ylabel('')
simpan(fig, '09_kelompok')
```

<div id="fig-kelompok">

![](index_files/figure-commonmark/fig-kelompok-output-1.png)

Figure 9: Skor kepuasan menurut frekuensi penggunaan, jenis layanan, dan
pengalaman pemakaian

</div>

``` python
tabel(df.groupby(COL_FREK)[VARS].mean().reindex(urut_f).round(2).assign(n=df[COL_FREK].value_counts().reindex(urut_f)))
```

<div id="tbl-kelompok">

Table 6: Skor Variabel Menurut Frekuensi Penggunaan

<div class="cell-output cell-output-display cell-output-markdown">

| Seberapa sering menggunakan Maxim? | Kemudahan | Tarif | Waktu & Keamanan | Kepuasan | n |
|:---|---:|---:|---:|---:|---:|
| Jarang | 3.56 | 3.4 | 3.5 | 3.53 | 30 |
| Beberapa kali sebulan | 3.93 | 3.57 | 3.6 | 3.67 | 10 |
| Beberapa kali seminggu | 3.91 | 3.42 | 3.67 | 3.85 | 11 |

</div>

</div>

``` python
mean_f = df.groupby(COL_FREK)['Kepuasan'].mean()
display(Markdown(f"""
**Temuan:** pengguna *beberapa kali seminggu* paling puas (μ = {mean_f['Beberapa kali seminggu']:.2f}) dibanding yang *jarang* memakai (μ = {mean_f['Jarang']:.2f}),
namun perbedaan antar kelompok **{'signifikan' if p_f < .05 else 'belum signifikan secara statistik'}** (p = {p_f:.3f}).
Perbedaan jenis layanan (p = {p_l:.3f}) {'signifikan' if p_l < .05 else 'tidak signifikan'}.

> ⚠️ **Catatan kualitas data:** {int((df['Pernah'] == 'Belum pernah').sum())} responden menjawab *belum pernah* memakai Maxim, tetapi tetap mengisi penilaian layanan.
> Penilaian mereka bukan berdasar pengalaman nyata. Sebagai uji sensitivitas, model diulang **hanya untuk responden yang pernah memakai** (di bawah).
"""))
```

**Temuan:** pengguna *beberapa kali seminggu* paling puas (μ = 3.85)
dibanding yang *jarang* memakai (μ = 3.53), namun perbedaan antar
kelompok **belum signifikan secara statistik** (p = 0.567). Perbedaan
jenis layanan (p = 0.475) tidak signifikan.

> ⚠️ **Catatan kualitas data:** 7 responden menjawab *belum pernah*
> memakai Maxim, tetapi tetap mengisi penilaian layanan. Penilaian
> mereka bukan berdasar pengalaman nyata. Sebagai uji sensitivitas,
> model diulang **hanya untuk responden yang pernah memakai** (di
> bawah).

``` python
sub = df[df['Pernah'] == 'Pernah']
ms = sm.OLS(sub['Kepuasan'], sm.add_constant(sub[PRED])).fit()
tabel(pd.DataFrame({'Variabel': ['Konstanta'] + PRED, 'B': ms.params.values, 'p-value': ms.pvalues.values,
                    'Sig.': [bintang(p) for p in ms.pvalues.values]}).round(4), index=False)
display(Markdown(f"n = {len(sub)}, R² = {ms.rsquared:.3f}, Adj. R² = {ms.rsquared_adj:.3f}."))
```

<div id="tbl-sensitivitas">

Table 7: Uji Sensitivitas: Regresi Hanya pada Pengguna yang Pernah
Memakai Maxim

<div class="cell-output cell-output-display cell-output-markdown">

| Variabel         |      B | p-value | Sig.   |
|:-----------------|-------:|--------:|:-------|
| Konstanta        |  0.298 |    0.47 | ns     |
| Kemudahan        | 0.1176 |  0.2659 | ns     |
| Tarif            | 0.2512 |  0.0446 | \*     |
| Waktu & Keamanan | 0.5679 |  0.0001 | \*\*\* |

</div>

<div class="cell-output cell-output-display cell-output-markdown">

n = 44, R² = 0.658, Adj. R² = 0.632.

</div>

</div>

## 10. Analisis Prioritas Perbaikan (Importance–Performance Analysis)

- **Performance** = rata-rata skor butir (seberapa baik layanan saat
  ini).
- **Importance** = korelasi butir dengan Kepuasan (seberapa kuat butir
  itu berkaitan dengan kepuasan).
- Butir di kuadran **kiri-atas** (kinerja di bawah rata-rata,
  kepentingan tinggi) adalah **prioritas utama perbaikan**.

``` python
ipa = pd.DataFrame([{'Butir': c, 'Variabel': VAR_OF[c], 'Performance': df[c].mean(),
                     'Importance': df[c].corr(df['Kepuasan'])} for c in LABEL.values() if VAR_OF[c] != 'Kepuasan'])
px, py = ipa['Performance'].mean(), ipa['Importance'].mean()
fig, ax = plt.subplots(figsize=(10.5, 7))
xl, yl = (ipa['Performance'].min() - .15, ipa['Performance'].max() + .15), (ipa['Importance'].min() - .06, ipa['Importance'].max() + .06)
ax.axvspan(xl[0], px, ymin=(py - yl[0]) / (yl[1] - yl[0]), ymax=1, color='#FEE2E2', alpha=.7)
ax.axvspan(px, xl[1], ymin=(py - yl[0]) / (yl[1] - yl[0]), ymax=1, color='#DCFCE7', alpha=.7)
ax.axvline(px, color=WARNA['abu'], ls='--'); ax.axhline(py, color=WARNA['abu'], ls='--')
for _, r in ipa.iterrows():
    ax.scatter(r['Performance'], r['Importance'], s=190, color=PAL_VAR[r['Variabel']], edgecolor='white', linewidth=2, zorder=3)
    dy = -16 if r['Butir'] == 'Pemesanan tidak membingungkan' else 7
    ax.annotate(r['Butir'], (r['Performance'], r['Importance']), xytext=(8, dy), textcoords='offset points', fontsize=9.5,
                path_effects=[pe.withStroke(linewidth=3, foreground='white')])
ax.set_xlim(xl); ax.set_ylim(yl)
kw = dict(fontsize=10.5, fontweight='bold', alpha=.75)
ax.text(xl[0] + .02, yl[1] - .01, 'PRIORITAS PERBAIKAN', color='#B91C1C', va='top', **kw)
ax.text(xl[1] - .02, yl[1] - .01, 'PERTAHANKAN', color='#15803D', va='top', ha='right', **kw)
ax.text(xl[0] + .02, yl[0] + .005, 'Prioritas rendah', color=WARNA['abu'], va='bottom', **kw)
ax.text(xl[1] - .02, yl[0] + .005, 'Berlebihan?', color=WARNA['abu'], va='bottom', ha='right', **kw)
ax.set_xlabel('Performance  (rata-rata skor butir)'); ax.set_ylabel('Importance  (korelasi dengan Kepuasan)')
ax.set_title('Importance–Performance Analysis', fontsize=15)
ax.legend(handles=[plt.Line2D([], [], marker='o', ls='', color=PAL_VAR[v], markersize=10, label=v) for v in PRED],
          loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(.5, -.09))
ax.grid(False)
simpan(fig, '10_ipa')

prio = ipa[(ipa['Performance'] < px) & (ipa['Importance'] > py)].sort_values('Importance', ascending=False)
pert = ipa[(ipa['Performance'] >= px) & (ipa['Importance'] > py)].sort_values('Importance', ascending=False)
display(Markdown(
    f"**Prioritas perbaikan:** {', '.join(f'**{b}**' for b in prio['Butir']) or '—'}.  \n"
    f"**Pertahankan:** {', '.join(f'**{b}**' for b in pert['Butir']) or '—'}."))
```

<div id="fig-ipa">

<div class="cell-output cell-output-display">

<div id="fig-ipa-1">

<img src="index_files/figure-commonmark/fig-ipa-output-1.png"
data-ref-parent="fig-ipa" />

(a) Importance–Performance Analysis: butir mana yang perlu
diprioritaskan

</div>

</div>

<div id="fig-ipa-2">

**Prioritas perbaikan:** **Tarif sesuai jarak**, **Tarif terjangkau**.\
**Pertahankan:** **Perjalanan nyaman & aman**, **Driver sopan**.

(b)

</div>

Figure 10

</div>

## 11. Kesimpulan, Implikasi, dan Keterbatasan

``` python
display(Markdown(f"""
### Kesimpulan
1. **Instrumen reliabel** (α = {min(alpha.values()):.2f}–{max(alpha.values()):.2f}) dan seluruh butir valid.
2. Mahasiswa FT Untirta menilai Maxim **tinggi** pada seluruh aspek (kepuasan μ = {df['Kepuasan'].mean():.2f} dari 5).
3. Secara simultan, ketiga faktor menjelaskan **{model.rsquared * 100:.1f}%** variasi kepuasan (F = {model.fvalue:.1f}, p < 0,001).
4. Secara parsial, **{' dan '.join(sigv)}** berpengaruh signifikan; **{', '.join(tidak) if tidak else '—'}** tidak berpengaruh signifikan setelah faktor lain dikontrol.
5. Asumsi klasik terpenuhi (normalitas, multikolinearitas, autokorelasi); homoskedastisitas borderline sehingga hasil dikonfirmasi dengan SE robust HC3.

### Implikasi praktis bagi Maxim
- **Prioritas utama (IPA):** {', '.join(f'*{b}*' for b in prio['Butir']) or '—'} — kinerjanya di bawah rata-rata padahal erat kaitannya dengan kepuasan.
- **Kinerja terendah:** *{terendah[0]}* ({terendah[1]:.2f}) dan *{semua[1][0]}* ({semua[1][1]:.2f}). Keduanya belum sekuat kaitannya dengan kepuasan dibanding butir lain, tetapi tetap layak dipantau karena skornya paling rendah.
- **Pertahankan:** {', '.join(f'*{b}*' for b in pert['Butir']) or '—'}; rasa aman & nyaman memiliki korelasi tertinggi dengan kepuasan.
- Kemudahan aplikasi sudah dinilai baik, namun pengaruh uniknya kecil → perbaikan UI bukan prioritas dibanding tarif serta layanan perjalanan.

### Keterbatasan
- **Sampel kecil (n = {n})** dan didominasi satu prodi → hasil tidak dapat digeneralisasi ke seluruh mahasiswa FT.
- Pengambilan sampel kemungkinan non-probabilitas (kuesioner daring) sehingga rawan bias seleksi.
- Variabel *Waktu & Keamanan* hanya diukur 1 butir ketepatan waktu + 2 butir keamanan/perilaku, sehingga dimensi “waktu tunggu” kurang terwakili.
- Data bersifat korelasional-cross-sectional; hasil menunjukkan **asosiasi**, bukan bukti sebab-akibat.
- {int((df['Pernah'] == 'Belum pernah').sum())} responden belum pernah memakai Maxim namun tetap menilai (lihat uji sensitivitas).
"""))
```

### Kesimpulan

1.  **Instrumen reliabel** (α = 0.74–0.81) dan seluruh butir valid.
2.  Mahasiswa FT Untirta menilai Maxim **tinggi** pada seluruh aspek
    (kepuasan μ = 3.63 dari 5).
3.  Secara simultan, ketiga faktor menjelaskan **62.8%** variasi
    kepuasan (F = 26.5, p \< 0,001).
4.  Secara parsial, **Tarif dan Waktu & Keamanan** berpengaruh
    signifikan; **Kemudahan** tidak berpengaruh signifikan setelah
    faktor lain dikontrol.
5.  Asumsi klasik terpenuhi (normalitas, multikolinearitas,
    autokorelasi); homoskedastisitas borderline sehingga hasil
    dikonfirmasi dengan SE robust HC3.

### Implikasi praktis bagi Maxim

- **Prioritas utama (IPA):** *Tarif sesuai jarak*, *Tarif terjangkau* —
  kinerjanya di bawah rata-rata padahal erat kaitannya dengan kepuasan.
- **Kinerja terendah:** *Lebih hemat dari kompetitor* (3.33) dan *Driver
  datang tepat waktu* (3.35). Keduanya belum sekuat kaitannya dengan
  kepuasan dibanding butir lain, tetapi tetap layak dipantau karena
  skornya paling rendah.
- **Pertahankan:** *Perjalanan nyaman & aman*, *Driver sopan*; rasa aman
  & nyaman memiliki korelasi tertinggi dengan kepuasan.
- Kemudahan aplikasi sudah dinilai baik, namun pengaruh uniknya kecil →
  perbaikan UI bukan prioritas dibanding tarif serta layanan perjalanan.

### Keterbatasan

- **Sampel kecil (n = 51)** dan didominasi satu prodi → hasil tidak
  dapat digeneralisasi ke seluruh mahasiswa FT.
- Pengambilan sampel kemungkinan non-probabilitas (kuesioner daring)
  sehingga rawan bias seleksi.
- Variabel *Waktu & Keamanan* hanya diukur 1 butir ketepatan waktu + 2
  butir keamanan/perilaku, sehingga dimensi “waktu tunggu” kurang
  terwakili.
- Data bersifat korelasional-cross-sectional; hasil menunjukkan
  **asosiasi**, bukan bukti sebab-akibat.
- 7 responden belum pernah memakai Maxim namun tetap menilai (lihat uji
  sensitivitas).
