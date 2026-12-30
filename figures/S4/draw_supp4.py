"""Supplementary Fig. 6: radar panels a-i in the order of the figure, and their legend. FIG_OUT_DIR: output folder; inputs as in
generate_figure4_supplementary_panels.py."""
import os
from pathlib import Path
import generate_figure4_supplementary_panels as gp
import figure4_radar_grouped as rg
order = ('time_to_peak','rise_time','psp_rise_time_10_90','auc','decay_time','total_auc','initial_slope','symmetry_index','kurtosis')
data = gp.load_all()
metrics = {m[0]: m for m in gp.METRICS}
gp.METRICS = [metrics[k] for k in order]
gp.build_panels(data)
d = Path(os.environ['FIG_OUT_DIR'])
for letter, spec in zip('abcdefghi', gp.METRICS):
    for ext in ('.png', '.svg', '.tiff'):
        (d / f'Figure4{spec[3]}{ext}').rename(d / f'SuppFig4{letter}_Figure4{spec[3]}{ext}')
rg.save_legend(str(d / 'SuppFig4_legend'))
