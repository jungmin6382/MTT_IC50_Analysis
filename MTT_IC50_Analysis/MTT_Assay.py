#!/usr/bin/env python3
"""MTT data processing and IC50 estimation script converted from the notebook.

Usage: run from the `02_script` directory or invoke with `--data-dir` pointing to `../01_data`.
"""
from pathlib import Path
import argparse
import logging

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import os
import matplotlib
# If no DISPLAY (headless), switch to non-interactive Agg backend before importing pyplot
if not os.environ.get('DISPLAY'):
	matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_mtt_data(data_dir: Path):
	mtt_file = data_dir / 'mtt.xlsx'
	if mtt_file.exists():
		df_570 = pd.read_excel(mtt_file, sheet_name='570', index_col=0)
		df_630 = pd.read_excel(mtt_file, sheet_name='630', index_col=0)
	else:
		files = list(data_dir.glob('*.xlsx')) + list(data_dir.glob('*.xls'))
		if not files:
			raise FileNotFoundError(f'No Excel files found in {data_dir.resolve()}')
		file_570 = next((f for f in files if '570' in f.name), None)
		file_630 = next((f for f in files if '630' in f.name), None)
		if file_570 is None or file_630 is None:
			raise FileNotFoundError(f'Could not find separate 570/630 files in {data_dir.resolve()}; found: {[f.name for f in files]}')
		df_570 = pd.read_excel(file_570, index_col=0)
		df_630 = pd.read_excel(file_630, index_col=0)

	df_570.columns = df_570.columns.astype(str).str.strip()
	df_630.columns = df_630.columns.astype(str).str.strip()
	# Align and subtract
	if isinstance(df_570, pd.Series):
		df_570 = df_570.to_frame()
	if isinstance(df_630, pd.Series):
		df_630 = df_630.to_frame()
	df_570, df_630 = df_570.align(df_630, join='outer', axis=0)
	mtt = df_570.subtract(df_630, fill_value=0)

	return mtt


def ensure_column_names(mtt: pd.DataFrame):
	try:
		desired = ['0uM', '31.25uM', '62.5uM', '125uM', '250uM', '500uM', '1000uM', '2000uM']
		if len(desired) == mtt.shape[1]:
			mtt.columns = desired
	except Exception:
		pass
	mtt.columns = [str(c).strip() for c in mtt.columns]
	return mtt


def compute_viability(mtt: pd.DataFrame):
	baseline = mtt.loc[:, '0uM']
	if isinstance(baseline, pd.DataFrame):
		baseline = baseline.mean(axis=1)
	positive = baseline[baseline > 0]
	eps = 1e-6 if positive.empty else float(positive.min()) * 1e-3
	baseline = baseline.clip(lower=eps)

	viability_dict = {}
	for conc in mtt.columns.unique():
		subset = mtt.loc[:, conc]
		if isinstance(subset, pd.DataFrame):
			adjusted = subset.div(baseline, axis=0) * 100
			adjusted = adjusted.clip(upper=100)
			viability_dict[conc] = adjusted.values.flatten().tolist()
		else:
			adjusted = (subset.div(baseline) * 100).clip(upper=100)
			viability_dict[conc] = adjusted.tolist()

	for k, v in list(viability_dict.items()):
		viability_dict[k] = [float(x) for x in v]

	return viability_dict


def four_pl_fixed(x, hill, ic50, top_fixed, bottom_fixed):
	return bottom_fixed + (top_fixed - bottom_fixed) / (1.0 + (x / ic50) ** hill)


def fit_ic50_scipy(viability_dict: dict):
	conc_keys = [k for k in viability_dict.keys() if k != '0uM']
	conc_values = sorted([float(k.replace('uM', '')) for k in conc_keys])
	conc_fit = np.array(conc_values)

	# helper: find the original key string that matches a numeric concentration
	def _key_for(val):
		for k in conc_keys:
			try:
				if abs(float(k.replace('uM', '')) - float(val)) < 1e-8:
					return k
			except Exception:
				continue
		raise KeyError(f'No key found for concentration {val}')

	viab_fit = np.array([np.mean(viability_dict[_key_for(c)]) for c in conc_fit])

	all_vals = np.concatenate([np.array(v) for v in viability_dict.values()])
	# Set top to mean of 0uM (control) when available, otherwise fallback to 100
	if '0uM' in viability_dict:
		top_fixed = float(np.mean(viability_dict['0uM']))
	else:
		top_fixed = 100.0
	# Set bottom to mean of 2000uM when available, otherwise fallback to min observed
	if '2000uM' in viability_dict:
		bottom_fixed = float(np.mean(viability_dict['2000uM']))
	else:
		bottom_fixed = float(np.min(all_vals))

	def model(x, hill, ic50):
		return four_pl_fixed(x, hill, ic50, top_fixed, bottom_fixed)

	p0 = [1.0, 100.0]
	bounds = ([0.1, 1.0], [10.0, 10000.0])
	popt, pcov = curve_fit(model, conc_fit, viab_fit, p0=p0, bounds=bounds, maxfev=10000)
	hill, ic50 = popt

	# compute approximate 95% CI for ic50 from the covariance matrix
	try:
		perr = np.sqrt(np.diag(pcov))
		se_ic50 = float(perr[1])
		ic50_low = float(ic50 - 1.96 * se_ic50)
		ic50_high = float(ic50 + 1.96 * se_ic50)
	except Exception:
		ic50_low = ic50_high = float('nan')

	return {
		'hill': float(hill),
		'ic50': float(ic50),
		'top': top_fixed,
		'bottom': bottom_fixed,
		'ci': (ic50_low, ic50_high),
	}


def plot_4pl(conc_values, viability_dict, hill, ic50, top_fixed, bottom_fixed, ic50_ci=None):
	fig, ax = plt.subplots(figsize=(10, 6))
	conc_sorted = sorted([k for k in viability_dict.keys() if k != '0uM'], key=lambda x: float(x.replace('uM', '')))
	means, stds, conc_vals = [], [], []
	for conc in conc_sorted:
		vals = np.array(viability_dict[conc])
		means.append(np.mean(vals))
		stds.append(np.std(vals))
		conc_vals.append(float(conc.replace('uM', '')))

	means = np.array(means)
	stds = np.array(stds)
	conc_vals = np.array(conc_vals)

	rng = np.random.default_rng(0)
	for i, conc in enumerate(conc_sorted):
		vals = np.array(viability_dict[conc])
		jitter = rng.uniform(-0.04, 0.04, size=len(vals))
		ax.scatter(conc_vals[i] * 10 ** jitter, vals, color='steelblue', alpha=0.65, s=45, zorder=4)

	ax.errorbar(conc_vals, means, yerr=stds, fmt='D', color='black', ecolor='black', elinewidth=2, capsize=6, capthick=2, markersize=7, zorder=6, label='Mean ± SD')

	x_fit = np.logspace(np.log10(conc_vals[0]) - 0.5, np.log10(conc_vals[-1]) + 0.5, 300)
	y_fit = four_pl_fixed(x_fit, hill, ic50, top_fixed, bottom_fixed)
	ax.plot(x_fit, y_fit, color='crimson', linewidth=3, label=f'4PL Fit (Hill = {hill:.2f})', zorder=3)

	ax.axvline(ic50, color='forestgreen', linestyle='--', linewidth=2, label=f'IC50 = {ic50:.1f} μM', zorder=2)
	# shade 95% CI if provided
	if ic50_ci is not None:
		try:
			ic50_low, ic50_high = ic50_ci
			if not (np.isnan(ic50_low) or np.isnan(ic50_high)):
				ax.axvspan(ic50_low, ic50_high, alpha=0.15, color='forestgreen', label='95% CI', zorder=1)
		except Exception:
			pass
	ax.axhline((top_fixed + bottom_fixed) / 2, color='gray', linestyle=':', linewidth=1.5, alpha=0.5)
	# place IC50 label to the right of the IC50 vertical line (20% to the right)
	x_text = ic50 * 1.20
	y_text = (top_fixed + bottom_fixed) / 2 + (top_fixed - bottom_fixed) * 0.05
	ax.text(x_text, y_text, f'{ic50:.1f} μM', color='forestgreen', fontsize=10, va='center', ha='left')

	# IC50 + 95% CI info box (upper right)
	if ic50_ci is not None and not (np.isnan(ic50_ci[0]) or np.isnan(ic50_ci[1])):
		info_text = f'95% CI: {ic50_ci[0]:.1f}–{ic50_ci[1]:.1f} μM'
	else:
		info_text = '95% CI: N/A'
	ax.text(0.97, 0.95, info_text, transform=ax.transAxes, fontsize=10,
			va='top', ha='right',
			bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='forestgreen', alpha=0.9))

	ax.set_xscale('log')
	ax.set_xticks(conc_vals)
	def _label_for(c):
		c = float(c)
		if float(c).is_integer():
			return f"{int(c)} μM"
		return f"{c:g} μM"
	ax.set_xticklabels([_label_for(c) for c in conc_vals], fontsize=11)
	ax.xaxis.set_minor_locator(plt.NullLocator())
	ax.set_xlabel('H2O2 Concentration (μM, log scale)', fontsize=12, fontweight='bold')
	ax.set_ylabel('Cell Viability (%of Control)', fontsize=12, fontweight='bold')
	ax.set_title(f'IC50 of H2O2 in HEK293T (24 h, MTT)', fontsize=13, fontweight='bold')
	ax.set_ylim(bottom_fixed - 10, top_fixed + 15)
	ax.grid(True, alpha=0.3, which='major')
	ax.legend(fontsize=10, loc='upper right', bbox_to_anchor=(1.0, 0.82))
	plt.tight_layout()
	return fig


def run_lmfit_analysis(viability_dict, save_path: Path):
	try:
		from lmfit import Model
	except Exception:
		logging.info('lmfit not installed; skipping lmfit analysis')
		return None

	conc_map = {}
	for k in viability_dict.keys():
		if k.endswith('uM') and k != '0uM':
			conc_map[k] = float(k.replace('uM', ''))

	x_all, y_all = [], []
	for label, num in conc_map.items():
		vals = viability_dict[label]
		x_all.extend([num] * len(vals))
		y_all.extend(vals)

	x_all = np.array(x_all)
	y_all = np.array(y_all)

	def four_pl(x, top, bottom, ic50, hill):
		return bottom + (top - bottom) / (1 + (x / ic50) ** hill)

	model = Model(four_pl)
	params = model.make_params(top=100, bottom=5, ic50=100, hill=1.5)
	params['top'].set(vary=False)
	params['bottom'].set(min=0, max=30)
	params['ic50'].set(min=1, max=10000)
	params['hill'].set(min=0.1, max=10)

	result = model.fit(y_all, params, x=x_all)
	try:
		ci = result.conf_interval()
		ic50_val = result.params['ic50'].value
		ic50_low = ci['ic50'][1][1]
		ic50_high = ci['ic50'][5][1]
	except Exception:
		ic50_val = result.params['ic50'].value
		ic50_low = ic50_high = np.nan

	fig = plt.figure(figsize=(10, 6))
	ax = fig.add_subplot(111)
	conc_values = np.array(sorted(set(conc_map.values())))
	rng = np.random.default_rng(0)
	# build reverse map: numeric -> original label string
	labels_for = {v: k for k, v in conc_map.items()}
	for num in conc_values:
		label = labels_for.get(num)
		if label is None:
			# fallback: find matching key by numeric comparison
			label = next((k for k, v in conc_map.items() if abs(v - num) < 1e-8), None)
		vals = np.array(viability_dict[label])
		jitter = rng.uniform(-0.04, 0.04, size=len(vals))
		ax.scatter(num * 10 ** jitter, vals, color='steelblue', alpha=0.65, s=45, zorder=4)

	means = [np.mean(viability_dict[labels_for[c]]) for c in conc_values]
	stds = [np.std(viability_dict[labels_for[c]]) for c in conc_values]
	ax.errorbar(conc_values, means, yerr=stds, fmt='D', color='black', ecolor='black', elinewidth=2, capsize=6, capthick=2, markersize=7, zorder=6, label='Mean ± SD')

	x_fit = np.logspace(np.log10(conc_values[0]) - 0.5, np.log10(conc_values[-1]) + 0.5, 300)
	y_fit = four_pl(x_fit, **{k: result.params[k].value for k in ['top', 'bottom', 'ic50', 'hill']})
	ax.plot(x_fit, y_fit, color='crimson', linewidth=3, label=f"4PL Fit (Hill = {result.params['hill'].value:.2f})", zorder=3)
	ax.axvline(ic50_val, color='forestgreen', linestyle='--', linewidth=2, label=f'IC50 = {ic50_val:.1f} μM', zorder=2)
	if not np.isnan(ic50_low):
		ax.axvspan(ic50_low, ic50_high, alpha=0.15, color='forestgreen', label='95% CI')

	# IC50 + 95% CI info box (upper right)
	if not np.isnan(ic50_low) and not np.isnan(ic50_high):
		info_text = f'95% CI: {ic50_low:.1f}–{ic50_high:.1f} μM'
	else:
		info_text = '95% CI: N/A'
	ax.text(0.97, 0.95, info_text, transform=ax.transAxes, fontsize=10,
			va='top', ha='right',
			bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='forestgreen', alpha=0.9))

	ax.set_xscale('log')
	all_ticks = sorted(set([10, 1000] + conc_values.tolist()))
	tick_labels = []
	for t in all_ticks:
		if t in [10, 1000]:
			exp = int(round(np.log10(t)))
			tick_labels.append(f'$10^{{{exp}}}$')
		else:
			if float(t).is_integer():
				tick_labels.append(f'{int(t)} μM')
			else:
				tick_labels.append(f'{t:g} μM')

	ax.set_xticks(all_ticks)
	ax.set_xticklabels(tick_labels, fontsize=11)
	ax.xaxis.set_minor_locator(plt.NullLocator())
	ax.set_xlabel('H2O2 Concentration (μM, log scale)', fontsize=12, fontweight='bold')
	ax.set_ylabel('Cell Viability (% of Control)', fontsize=12, fontweight='bold')
	ax.set_title('IC50 of H2O2 in HEK293T (24 h, MTT)', fontsize=13, fontweight='bold')
	ax.grid(True, alpha=0.3)
	ax.legend(fontsize=10, loc='upper right', bbox_to_anchor=(1.0, 0.82))
	plt.tight_layout()
	fig.savefig(save_path, dpi=300, bbox_inches='tight')
	return {'result': result, 'fig': fig, 'ic50': ic50_val, 'ci': (ic50_low, ic50_high)}


def main():
	parser = argparse.ArgumentParser(description='Process MTT data and compute IC50')
	parser.add_argument('--data-dir', default=None, help='Path to the 01_data folder (default: project-relative)')
	parser.add_argument('--save-lmfit', action='store_true', help='Run lmfit analysis and save plot')
	args = parser.parse_args()
	# If no data-dir provided, assume project layout and compute path relative to this script
	if args.data_dir:
		data_dir = Path(args.data_dir)
	else:
		data_dir = Path(__file__).resolve().parent.parent / '01_data'
	logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

	mtt = load_mtt_data(data_dir)
	mtt = ensure_column_names(mtt)
	viability_dict = compute_viability(mtt)

	try:
		sci_res = fit_ic50_scipy(viability_dict)
		logging.info(f"Scipy 4PL fit: IC50 = {sci_res['ic50']:.3f} uM, Hill = {sci_res['hill']:.4f}")
		fig = plot_4pl(sorted([float(k.replace('uM', '')) for k in viability_dict.keys() if k != '0uM']), viability_dict, sci_res['hill'], sci_res['ic50'], sci_res['top'], sci_res['bottom'], sci_res.get('ci'))
		# Save plot always to ensure output in headless environments
		scipy_save = data_dir / 'ic50_scipy.png'
		try:
			fig.savefig(scipy_save, dpi=300, bbox_inches='tight')
			logging.info(f'Saved SciPy 4PL plot to: {scipy_save.resolve()}')
		except Exception as _:
			logging.info('Could not save SciPy plot')
		# Only show interactive windows when a display is available and backend is interactive
		if os.environ.get('DISPLAY') and matplotlib.get_backend().lower() != 'agg':
			plt.show()
	except Exception as e:
		logging.error(f"Scipy fit failed: {e}")

	if args.save_lmfit:
		save_path = data_dir / 'ic50_lmfit.png'
		res = run_lmfit_analysis(viability_dict, save_path)
		if res is not None:
			logging.info(f'Saved lmfit plot to: {save_path.resolve()}')


if __name__ == '__main__':
	main()

