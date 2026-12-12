#!/usr/bin/env python3
"""Reproduce a theoretical SG diagnostic; never presented as deer evidence."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import savgol_coeffs, savgol_filter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'svg.fonttype':'none',
    'pdf.fonttype':42, 'axes.spines.top':False, 'axes.spines.right':False})
coeff = savgol_coeffs(5,2)
index = np.arange(-7,8)
raw = (index == 0).astype(float)
filtered = savgol_filter(raw,5,2)
frequency = np.linspace(0,5,1001)
response = np.sum(coeff[None,:]*np.cos(2*np.pi*frequency[:,None]*np.arange(-2,3)[None,:]/10),axis=1)
fig, axes = plt.subplots(1,2,figsize=(10.8,4.5))
fig.subplots_adjust(left=.075,right=.98,bottom=.23,top=.82,wspace=.3)
fig.suptitle('Short peaks can be attenuated before feature extraction', x=.075,ha='left',fontsize=16,fontweight='bold')
ax=axes[0]
ax.plot(index/10, raw, color='#0e746c',marker='o',lw=2,label='Raw input')
ax.plot(index/10, filtered, color='#d27835',marker='s',lw=2,label='SG: 5 points, degree 2')
ax.set(xlim=(-.5,.5),ylim=(-.16,1.13),xlabel='Time from impulse center (s)',ylabel='Amplitude relative to raw peak',title='A  Idealized one-sample impulse')
ax.axhline(0,color='#b4bfbb',lw=.8,zorder=0)
ax.annotate('48.6% of original height',xy=(0,coeff[2]),xytext=(.05,.72),fontsize=10,arrowprops={'arrowstyle':'->','color':'#596c69'})
ax.legend(loc='upper left',frameon=False,fontsize=8.5)
ax=axes[1]
ax.plot(frequency,response,color='#d27835',lw=2.3)
ax.axhline(0,color='#849692',lw=.8)
for freq in (1,2,3):
    gain=float(np.sum(coeff*np.cos(2*np.pi*freq*np.arange(-2,3)/10)))
    ax.scatter([freq],[gain],color='#0e746c',zorder=3)
    ax.annotate(f'{gain:.1%}',(freq,gain),xytext=(0,9),textcoords='offset points',ha='center',fontsize=9)
ax.set(xlim=(0,5),ylim=(-.45,1.2),xlabel='Signal frequency (Hz)',ylabel='Signed amplitude gain',title='B  Frequency response at assumed 10 Hz')
ax.text(3.35,-.37,'Negative gain:\nphase inversion',fontsize=8.5,color='#5b6d69')
fig.text(.075,.09,'Theoretical illustration at uniform 10 Hz; not a recorded Running trace or measured classification effect.',fontsize=9,color='#465a56')
fig.text(.075,.045,'Actual physical filter width depends on recorded cadence. Raw motion features are tested separately on held-out animals.',fontsize=9,color='#465a56')
stem='CM07_smoothing_peak_diagnostic'
for ext in ('pdf','svg','png'):
    fig.savefig(OUT/(stem+'.'+ext),dpi=300,facecolor='white')
plt.close(fig)
with (OUT/'smoothing_response_exact.csv').open('w',newline='') as f:
    writer=csv.writer(f);writer.writerow(['frequency_hz_assuming_uniform_10hz','signed_amplitude_gain'])
    writer.writerows(zip(frequency,response))
record={'status':'theoretical_illustration','filter':{'window_samples':5,'polyorder':2,'coefficients':coeff.tolist()},
    'assumed_sampling_hz':10,'impulse_center_retention':float(coeff[2]),
    'sources':['https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_coeffs.html','https://doi.org/10.1021/acsmeasuresciau.1c00054'],
    'limitations':['Not observed Running data or proof of the cause of classification errors.','Uniform cadence is assumed for frequency units; recorded timestamps may be uneven.','Unsmoothed inputs can retain noise as well as useful transients.'],
    'files':{ext:stem+'.'+ext for ext in ('pdf','svg','png')}}
(OUT/'smoothing_diagnostic.json').write_text(json.dumps(record,indent=2)+'\n')

caption = ("Theoretical response of the five-point quadratic SG filter at assumed uniform 10 Hz. "
    "An isolated one-sample impulse retains 48.57% at its center. This is not recorded Running "
    "data or proof of a classification effect. Actual filter duration depends on measured cadence. "
    "The raw-motion test changes only the 36 movement predictors, retaining the original 104.")
manifest_path=OUT/'context_figures_manifest.json'
if manifest_path.is_file():
    manifest=json.loads(manifest_path.read_text())
    manifest['figures']=[f for f in manifest['figures'] if f['id']!=stem]
    manifest['figures'].append({'id':stem,'title':'Short peaks and SG filtering',
        'caption':caption,'sources':record['sources'],'files':record['files']})
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
readme=OUT/'README.md'
if readme.is_file():
    text=readme.read_text().split('\n## CM07_smoothing_peak_diagnostic:')[0]
    text+='\n## CM07_smoothing_peak_diagnostic: Short peaks and SG filtering\n\n'+caption+'\n\n'
    text+='[PDF](CM07_smoothing_peak_diagnostic.pdf) | [SVG](CM07_smoothing_peak_diagnostic.svg) | [PNG](CM07_smoothing_peak_diagnostic.png)\n\n'
    text+='Reproduce after CM01–CM06: `python scripts/build_smoothing_diagnostic.py`. '
    text+='Exact values and coefficient/source metadata: `smoothing_response_exact.csv`, `smoothing_diagnostic.json`.\n'
    readme.write_text(text)

print(json.dumps({'impulse_retention':coeff[2], 'files':record['files']}))
