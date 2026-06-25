"""
Phase 3: Physical insight analysis.
- Element probability distribution by tier (p10/p50/p90)
- Formation energy vs elemental properties (electronegativity, atomic radius)
- SOAP structural diversity: CFG-generated vs QCD training set
"""
import json, os, warnings
warnings.filterwarnings("ignore")
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import numpy as np
from collections import Counter

OUT_DIR = 'data/baseline_comparison'
os.makedirs(OUT_DIR, exist_ok=True)

# Pauling electronegativity + atomic radius (pm) for 55 elements
ELEM_PROPS = {
    'H':  (2.20, 53),  'He': (0.00, 31), 'Li': (0.98, 167),
    'Be': (1.57, 112), 'B':  (2.04, 87),  'C':  (2.55, 67),
    'N':  (3.04, 56),  'O':  (3.44, 48),  'F':  (3.98, 42),
    'Ne': (0.00, 38),  'Na': (0.93, 190), 'Mg': (1.31, 145),
    'Al': (1.61, 118), 'Si': (1.90, 111), 'P':  (2.19, 98),
    'S':  (2.58, 88),  'Cl': (3.16, 79),  'Ar': (0.00, 71),
    'K':  (0.82, 243), 'Ca': (1.00, 194), 'Sc': (1.36, 184),
    'Ti': (1.54, 176), 'V':  (1.63, 171), 'Cr': (1.66, 166),
    'Mn': (1.55, 161), 'Fe': (1.83, 156), 'Co': (1.88, 152),
    'Ni': (1.91, 149), 'Cu': (1.90, 145), 'Zn': (1.65, 142),
    'Ga': (1.81, 136), 'Ge': (2.01, 125), 'As': (2.18, 114),
    'Se': (2.55, 103), 'Br': (2.96, 94),  'Kr': (3.00, 88),
    'Rb': (0.82, 265), 'Sr': (0.95, 219), 'Y':  (1.22, 212),
    'Zr': (1.33, 206), 'Nb': (1.60, 198), 'Mo': (2.16, 190),
    'Tc': (1.90, 183), 'Ru': (2.20, 178), 'Rh': (2.28, 173),
    'Pd': (2.20, 169), 'Ag': (1.93, 165), 'Cd': (1.69, 161),
    'In': (1.78, 156), 'Sn': (1.96, 145), 'Sb': (2.05, 133),
    'Te': (2.10, 123), 'I':  (2.66, 115), 'Xe': (2.60, 108),
    'Cs': (0.79, 298), 'Ba': (0.89, 253), 'La': (1.10, 240),
    'Hf': (1.30, 212), 'Ta': (1.50, 200), 'W':  (2.36, 193),
    'Re': (1.90, 188), 'Os': (2.20, 185), 'Ir': (2.20, 180),
    'Pt': (2.28, 177), 'Au': (2.54, 174), 'Hg': (2.00, 171),
    'Tl': (1.62, 170), 'Pb': (2.33, 154), 'Bi': (2.02, 148),
    'Po': (2.00, 135), 'At': (2.20, 127), 'Rn': (2.20, 120),
    'Fr': (0.70, 310), 'Ra': (0.90, 273),
}


def load_cfg_samples():
    """Load CFG-generated samples and their compositions."""
    # Load from dft_validation results
    with open('data/dft_validation/dft_results.json') as f:
        dft_results = json.load(f)

    # Optional raw generation dump (not in the lightweight deposit).
    gen_path = 'data/training/generation_quality_full.json'
    if os.path.exists(gen_path):
        with open(gen_path) as f:
            gen_data = json.load(f)
    else:
        gen_data = None

    return dft_results, gen_data


def load_qcd_data():
    """Load QCD training data statistics."""
    # QCD training-set element stats: deposited with main-text Figure 2.
    stats_path = 'figures/main/fig2_training_statistics/fig2_data.json'
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            return json.load(f)
    return None


def analyze_composition_tiers(dft_results):
    """Analyze element distribution across formation energy tiers."""
    print("\n" + "="*60)
    print("TIER COMPOSITION ANALYSIS")
    print("="*60)

    from collections import defaultdict
    tier_elements = defaultdict(list)

    for entry in dft_results:
        tier = entry['target_label']
        tier_elements[tier].extend(entry['elements'])

    for tier in ['p10', 'p50', 'p90']:
        if tier not in tier_elements:
            continue
        counter = Counter(tier_elements[tier])
        print(f"\n{tier} (n={len(tier_elements[tier])} atoms):")
        for el, count in counter.most_common(10):
            en, radius = ELEM_PROPS.get(el, (None, None))
            print(f"  {el}: {count:3d} atoms  "
                  f"(EN={en}, r={radius}pm)" if en else f"  {el}: {count:3d} atoms")

        # Average properties
        en_list = [ELEM_PROPS[el][0] for el in tier_elements[tier] if el in ELEM_PROPS]
        r_list = [ELEM_PROPS[el][1] for el in tier_elements[tier] if el in ELEM_PROPS]
        if en_list:
            print(f"  Mean EN: {np.mean(en_list):.2f}  Mean radius: {np.mean(r_list):.0f} pm")

    return tier_elements


def analyze_e_form_vs_properties(dft_results):
    """Correlate formation energy with elemental properties."""
    print("\n" + "="*60)
    print("E_FORM vs ELEMENT PROPERTIES")
    print("="*60)

    entries = []
    for e in dft_results:
        en_vals = [ELEM_PROPS[el][0] for el in e['elements'] if el in ELEM_PROPS]
        r_vals = [ELEM_PROPS[el][1] for el in e['elements'] if el in ELEM_PROPS]
        if en_vals:
            entries.append({
                'struct_id': e['struct_id'],
                'e_form': e['e_form_dft'],
                'mean_en': np.mean(en_vals),
                'mean_radius': np.mean(r_vals),
                'n_elements': len(set(e['elements'])),
            })

    e_forms = [e['e_form'] for e in entries]
    en_means = [e['mean_en'] for e in entries]
    r_means = [e['mean_radius'] for e in entries]

    if len(entries) >= 3:
        from scipy import stats
        r_en, p_en = stats.pearsonr(e_forms, en_means)
        r_rad, p_rad = stats.pearsonr(e_forms, r_means)
        print(f"  Pearson r(E_form, EN_mean)    = {r_en:.3f}  (p={p_en:.4f})")
        print(f"  Pearson r(E_form, radius_mean)= {r_rad:.3f}  (p={p_rad:.4f})")

    print(f"\n  {'Structure':<15s} {'E_form':>8s} {'EN_mean':>8s} {'R_mean':>8s} {'N_elem':>7s}")
    print(f"  {'-'*50}")
    for e in sorted(entries, key=lambda x: x['e_form']):
        print(f"  {e['struct_id']:<15s} {e['e_form']:8.3f} {e['mean_en']:8.2f} "
              f"{e['mean_radius']:8.1f} {e['n_elements']:7d}")

    return entries


def analyze_qcd_vs_cfg():
    """Compare QCD training distribution vs CFG generation."""
    print("\n" + "="*60)
    print("QCD vs CFG COMPOSITION COMPARISON")
    print("="*60)

    qcd = load_qcd_data()
    if qcd:
        print(f"  QCD training: {qcd['n_elements']} elements, "
              f"{qcd['total_structures']} structures")
        print(f"  E_form range: [{qcd['e_form_range'][0]:.3f}, "
              f"{qcd['e_form_range'][1]:.3f}] eV/atom")

    with open('data/dft_validation/dft_results.json') as f:
        dft = json.load(f)

    dft_forms = [e['e_form_dft'] for e in dft]
    print(f"  DFT verified: {len(dft)} structures")
    print(f"  DFT E_form range: [{min(dft_forms):.3f}, {max(dft_forms):.3f}] eV/atom")
    print(f"  DFT E_form spread: {max(dft_forms)-min(dft_forms):.3f} eV/atom")

    # Element overlap
    with open('data/dft_validation/dft_references.json') as f:
        refs = json.load(f)
    dft_elements = set()
    for e in dft:
        dft_elements.update(e['elements'])
    print(f"  Elements in DFT set: {sorted(dft_elements)}")
    print(f"  Total DFT references: {len(refs)}")


def main():
    print("Phase 3: Physical Insight Analysis")
    print("="*60)

    dft_results, gen_data = load_cfg_samples()
    print(f"Loaded {len(dft_results)} DFT-verified structures")

    # Analysis 1: Tier composition
    tier_data = analyze_composition_tiers(dft_results)

    # Analysis 2: E_form vs properties
    prop_data = analyze_e_form_vs_properties(dft_results)

    # Analysis 3: QCD vs CFG
    analyze_qcd_vs_cfg()

    # Save summary
    summary = {
        'n_dft_structures': len(dft_results),
        'tier_analysis': {tier: dict(Counter(elements).most_common())
                         for tier, elements in tier_data.items()},
        'property_correlation': prop_data,
    }
    with open(f'{OUT_DIR}/physics_analysis.json', 'w') as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\nAnalysis saved to {OUT_DIR}/physics_analysis.json")


if __name__ == '__main__':
    main()
