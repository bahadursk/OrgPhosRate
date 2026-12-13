# OrgPhosRate data

All rates in s⁻¹, lifetimes in s (τf in ns), wavelengths in nm, energies in eV, temperatures in K. Empty cell = not
reported.

## orgphosrate_kp_dataset.csv (one row per molecule and measurement condition)

| Column | Meaning |
|---|---|
| record_id | Row identifier (R0001 …) |
| molecular_class | One of nine classes assigned from the structure (Table S1 of the paper) |
| source_id, doi, citation, source_loc | Paper (see sources.csv), its DOI and citation, and the table, figure or page the values come from |
| label, name | Compound label used in the paper, and its name |
| smiles, smiles_status | SMILES as entered; valid, tentative (substituent position or salt form assumed) or missing |
| canonical_smiles, smiles_protio, inchikey, formula, mw, deuterated | RDKit canonical SMILES (isotopes kept), the same without isotopes, InChIKey, formula, molar mass, deuteration flag |
| host, doping, state | Matrix material (`neat` = no host), dopant concentration, and physical state |
| temperature_K, atmosphere | Measurement temperature and atmosphere |
| phi_f, tau_f_ns, lambda_f_nm | Fluorescence quantum yield, lifetime and peak |
| kr_S_s-1, kISC_s-1 | Radiative rate of S1 and intersystem-crossing rate |
| phi_isc, phi_isc_method | Intersystem-crossing yield and how it was obtained |
| phi_p, tau_p_s, lambda_p_nm | Phosphorescence quantum yield, lifetime and peak(s) |
| kp_s-1, kp_source | Phosphorescence rate constant and its origin: reported (printed in the paper), derived (Φp / (Φisc·τp) with a measured Φisc) or estimate (Φisc taken as 1 − Φf) |
| knr_T_s-1, kq_s-1 | Non-radiative decay rate of T1 and quenching rate, where given |
| kp_calc_s-1, ET1_calc_eV | Calculated kp and T1 energy reported in the paper |
| training_exclusion | Why a row is not used for training: duplicate measurement, upper limit, or kp not measured for this sample |

## Other files

| File | Content |
|---|---|
| molecules.csv | Unique structures with class, formula, number of rows and source papers |
| sources.csv | Source papers: ID, year, journal, volume and pages, DOI, citation, number of rows, and how the paper is used |
| training_rows.csv | Rows used for the training set (room temperature, solid state, single neutral molecule) |
| training_molecules.csv | Training targets: one log10 kp per structure (median of its rows) with its tier (measured or estimate) |
| training_set_log.txt | How many rows each filter removed |
| external/kp_77K_benchmark.csv | External test set: 77 K kp of 15 molecules from de Souza et al., J. Chem. Theory Comput. 2019 |
