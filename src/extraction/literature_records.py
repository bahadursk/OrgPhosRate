"""Literature RTP / phosphorescence records that are not stored as per-paper JSON files.
Each dict uses the columns of data/extraction/literature_table.csv. Built by literature_to_table.py.

kp_source:
  reported  = kp printed by the paper (often Phi_p/tau_p with Phi_isc ~ 1 assumed by the authors)
  derived   = computed here as Phi_p/(Phi_isc*tau_p) with Phi_isc MEASURED (phi_isc_method says how)
  estimate  = computed here as Phi_p/((1-Phi_f)*tau_p), i.e. Phi_isc assumed = 1-Phi_f (Phi_f=0 if no fluorescence reported)
smiles_status 'tentative' = substituent position or salt form assumed (see note).
Values flagged 'summary' in note are approximate and are excluded from kp.
"""

NK='Chem. Lett. 2020, 49, 921 (Nakamura, Miura; Osaka)'; NKD='10.1246/cl.200278'
KM='Chem. Sci. 2021, 12, 14363 (Komura, Tani; Osaka)'; KMD='10.1039/d1sc03800a'
AP='cited in Hirata, Appl. Phys. Rev. 2022, 9, 011304'; APD='10.1063/5.0066613'
tBu='C(C)(C)C'
g={'2a':'CC(C)(C)c1ccc2oc3nc4c(nc3c2c1)oc1ccc(C(C)(C)C)cc14','2b':'Cc1ccc2oc3nc4c(nc3c2c1)oc1ccc(C)cc14','2c':'c1ccc2c(c1)oc1nc3c(nc12)oc1ccccc13',
   '4':'CC(C)(C)c1ccc2oc3cc4c(cc3c2c1)oc1ccc(C(C)(C)C)cc14','6a':'CC(C)(C)c1ccc2oc3nc4oc5ccc(C(C)(C)C)cc5c4nc3c2c1','6b':'Cc1ccc2oc3nc4oc5ccc(C)cc5c4nc3c2c1','6c':'c1ccc2c(c1)oc1nc3oc4ccccc4c3nc12'}
h={'1a':'2,5-bis[2-bromo-4-(tert-butyl)phenoxy]pyrazine crystal','1b':'2,5-bis(2-bromo-4-methylphenoxy)pyrazine crystal','3':'non-brominated 2,5-bis(4-tert-butylphenoxy)pyrazine crystal',
   '5a':'2,6-bis[2-bromo-4-(tert-butyl)phenoxy]pyrazine crystal','5b':'2,6-bis(2-bromo-4-methylphenoxy)pyrazine crystal'}
gn={'2a':'3,9-di-tert-butylbisbenzofuro[2,3-b:2\',3\'-e]pyrazine','2b':'dimethyl bisbenzofuro[2,3-b:2\',3\'-e]pyrazine','2c':'bisbenzofuro[2,3-b:2\',3\'-e]pyrazine',
    '4':'di-tert-butyl bisbenzofurobenzene (benzo[1,2-b:4,5-b\']bisbenzofuran)','6a':'di-tert-butyl bisbenzofuro-pyrazine (2,6-isomer)','6b':'dimethyl bisbenzofuro-pyrazine (2,6-isomer)','6c':'bisbenzofuro-pyrazine (2,6-isomer)'}

rows = []

for e,gu,ho,lf,lp,pf,pp,tp,cont in [(1,'2a','1a',405,547,.15,.03,.874,'~1 wt%'),(2,'2a','3','368',553,.13,.001,.970,'~2 wt%'),(3,'4','1a',387,496,.28,.09,.750,'~3 wt%'),(4,'2b','1b',406,549,.16,.04,.291,'~2 wt%'),
    (5,'2c','1b',417,547,.20,.02,.370,'feed 0.1:10'),(6,'6a','5a',408,499,.16,.10,.740,'feed 0.1:10'),(7,'6b','5b',399,497,.07,.04,.280,'feed 0.1:10'),(8,'6c','5a',425,None,.23,None,None,'feed 0.1:10'),(9,'6c','5b',403,482,.09,.38,.290,'feed 0.1:10')]:
    rows.append(dict(source=NK,doi=NKD,label=f'{gu}@{ho}',name=gn[gu],smiles=g[gu],host=h[ho],doping=cont,state='guest-host crystal',temperature_K=298,
      phi_f=pf,lambda_f_nm=lf,phi_p=pp,tau_p_s=tp,lambda_p_nm=lp,source_loc=f'Table 2 entry {e}',
      note='structures built from names/synthesis (cyclized ether); external heavy-atom (Br) host; Phi_isc not measured'))
s3='CC(C)[Si](C(C)C)(C(C)C)c1cc(Br)c(C(=O)C(=O)c2oc([Si](C(C)C)(C(C)C)C(C)C)cc2Br)s1'
n3='1-(3-bromo-5-(triisopropylsilyl)thiophen-2-yl)-2-(3-bromo-5-(triisopropylsilyl)furan-2-yl)ethane-1,2-dione (3)'
rows.append(dict(source=KM,doi=KMD,label='3 (liquid)',name=n3,smiles=s3,host='neat supercooled liquid',state='solvent-free liquid',atmosphere='air',temperature_K=298,phi_p=.010,tau_p_s=16e-6,lambda_p_nm=574,kp_reported=650,knr_reported=62000,source_loc='Table 1, Fig 1c',note='kp = Phi_p/tau_p (assumes Phi_isc = 1); no fluorescence detected; crystal is non-emissive'))
rows.append(dict(source=KM,doi=KMD,label='3 (cyclohexane)',name=n3,smiles=s3,host='cyclohexane 2.2e-4 M, Ar',state='solution',temperature_K=298,phi_p=.0004,tau_p_s=33e-6,kp_reported=12,knr_reported=30000,source_loc='Table 1',note='kp = Phi_p/tau_p (assumes Phi_isc = 1); relative Phi_p'))
for lab,name,smi,host,pp,tp,lp,note in [
 ('22(i)','vanillic acid','COc1cc(C(=O)O)ccc1O','PVA (amorphous)',.0938,.1013,450,'lambda_p approximate'),
 ('22(ii)','tetraethyl biphenyl-4,4\'-diylbis(phosphonoacetate)','CCOC(=O)C(c1ccc(-c2ccc(C(C(=O)OCC)P(=O)(OCC)OCC)cc2)cc1)P(=O)(OCC)OCC','PVA (amorphous)',.054,2.06,453,'phosphorescence peaks 453, 482, 512 nm'),
 ('22(iii)','trimesic acid','OC(=O)c1cc(C(=O)O)cc(C(=O)O)c1','TMA + H2O co-crystal',.461,1.67,406,''),
 ('22(iv)','tetrasodium pyromellitate','[Na+].[Na+].[Na+].[Na+].[O-]C(=O)c1cc(C([O-])=O)c(C([O-])=O)cc1C([O-])=O','Na+ ionic crystal',.816,.199,407,''),
 ('22(v)','pyromellitate tetrakis(1-phenylethylammonium)','CC([NH3+])c1ccccc1.CC([NH3+])c1ccccc1.CC([NH3+])c1ccccc1.CC([NH3+])c1ccccc1.[O-]C(=O)c1cc(C([O-])=O)c(C([O-])=O)cc1C([O-])=O','cationic host crystal',.965,.185,454,'stereochemistry of the ammonium not given'),
 ('22(viii)','tetrapotassium coronene tetracarboxylate','','PVA (amorphous)',.234,2.46,532,'substitution pattern not resolvable from the reprinted figure'),
 ('23(i)','dibenzo[b,d]furan-2-yl(phenyl)methanone','O=C(c1ccccc1)c1ccc2oc3ccccc3c2c1','crystal',.345,.232,515,'peaks 515, 550 nm'),
 ('23(ii)','1,4-dibenzoyl-2,5-bis(tert-butyldimethylsiloxy)benzene','CC(C)(C)[Si](C)(C)Oc1cc(C(=O)c2ccccc2)c(O[Si](C)(C)C(C)(C)C)cc1C(=O)c1ccccc1','crystal',.64,.0983,526,''),
 ('23(iii)','9-(omega-bromoalkyl)carbazole','','crystal',.395,.2,554,'chain length not given; efficient pRTP shown to come from isomer impurity'),
 ('23(iv)','melamine / isophthalic acid framework','Nc1nc(N)nc(N)n1.OC(=O)c1cccc(C(=O)O)c1','co-crystal framework',.243,1.91,466,'peaks 466, 488 nm'),
 ('23(v)','2,4,6-trimethoxy-1,3,5-triazine (drawn with cyanuric acid)','COc1nc(OC)nc(OC)n1','crystalline powder',.312,.75,505,'figure also shows cyanuric acid; text names only the triazine'),
 ('23(vi)','9-(bromodibenzothiophenyl)carbazole','','crystal',.412,.54,549,'positions not resolvable; possible Bd-isomer impurity'),
 ('23(vii)','9-(4-((2-bromophenyl)sulfonyl)phenyl)carbazole','O=S(=O)(c1ccc(-n2c3ccccc3c3ccccc32)cc1)c1ccccc1Br','crystal',.521,.180,550,'possible Bd-isomer impurity'),
 ('23(viii)','9-(3-bromo-4-(phenylsulfonyl)phenyl)carbazole','O=S(=O)(c1ccccc1)c1ccc(-n2c3ccccc3c3ccccc32)cc1Br','crystal',.2735,.265,550,'possible Bd-isomer impurity; Br position read from figure')]:
    rows.append(dict(source=AP+f' Fig. {lab.split("(")[0]}',doi=APD,label='APR-'+lab,name=name,smiles=smi,host=host,state='dispersed' if lab.startswith('22') else 'aggregated/crystal',atmosphere='air',temperature_K=298,
      phi_p=pp,tau_p_s=tp,lambda_p_nm=lp,source_loc=f'APR 2022 Fig. {lab}',note=(note+'; no Phi_isc, so no kp').strip('; ')))



PTZ = 'N4c5ccccc5Sc5ccccc54'
PTZ_Me = 'N4c5c(C)cccc5Sc5ccccc54'
PTZ_iPr = 'N4c5c(C(C)C)cccc5Sc5ccccc54'
PTZ_tBu = 'N4c5c(C(C)(C)C)cccc5Sc5ccccc54'
def dbt28(d):  # 2,8-disubstituted dibenzothiophene, substituent para to the C-S carbon
    return f'c1({d})ccc2sc3ccc({d})cc3c2c1'

XYL = 'c1c(C)cccc1C'
TIPS = '[Si](C(C)C)(C(C)C)C(C)C'
SIBU3 = '[Si](CCCC)(CCCC)CCCC'
CZ = 'n2c3ccccc3c3ccccc32'
NPB = 'c1ccc(cc1)N(c1ccc(cc1)-c1ccc(cc1)N(c1ccccc1)c1cccc2ccccc12)c1cccc2ccccc12'
PMDI_EH = 'CCCCC(CC)CN1C(=O)c2cc3c(cc2C1=O)C(=O)N(CC(CC)CCCC)C3=O'

R = []
def add(**kw):
    R.append(kw)

# ---------------- Reineke group (TU Dresden) ----------------
S = 'J. Phys. Chem. C 2017, 121, 14946 (Salas Redondo ... Reineke; TU Dresden)'; SD = '10.1021/acs.jpcc.7b04529'
for lab, host, pf, tf, pp, tp, tpa in [('NPB@PMMA-sc', 'PMMA (spin-coated)', .231, 2.6, .026, .3226, .0104),
                                       ('NPB@TCTA-sc', 'TCTA (spin-coated)', .304, 3.4, .004, .0956, .0101),
                                       ('NPB@TCTA-evap', 'TCTA (co-evaporated)', .316, 2.0, .002, .0538, .0071)]:
    add(source=S, doi=SD, label=lab, name='NPB, N,N\'-di(1-naphthyl)-N,N\'-diphenylbenzidine', smiles=NPB, host=host, doping='2 wt%', state='doped film',
        atmosphere='N2', temperature_K=293, phi_f=pf, tau_f_ns=tf, lambda_f_nm={'PMMA (spin-coated)': 425, 'TCTA (spin-coated)': 440}.get(host, 430),
        phi_p=pp, tau_p_s=tp, lambda_p_nm=540, source_loc='Table 1 (tau_P column header says ns, values are ms per text)',
        note=f'tau_p in air {tpa} s; PLQY by integrating sphere (de Mello); kp(rad) said to be host-independent')
add(source='Appl. Phys. Lett. 2013, 103, 093302 (Reineke, ... Baldo; MIT)', doi='', label='(BzP)PB@PMMA',
    name="N,N'-bis(4-benzoylphenyl)-N,N'-diphenylbenzidine",
    smiles='O=C(c1ccccc1)c1ccc(cc1)N(c1ccccc1)c1ccc(cc1)-c1ccc(cc1)N(c1ccccc1)c1ccc(cc1)C(=O)c1ccccc1',
    host='PMMA', doping='2 wt%', state='doped film', atmosphere='N2', temperature_K=293, tau_f_ns='2.0/5.1 (biexp)', tau_p_s=.208,
    source_loc='text, Fig. 3',
    note='Phi_p only bounded (>=0.5, authors\' estimate from 7.4% phosphorescence share and 93->74% QY drop); total PLQY 0.74 cw; paper quotes 2.4 s-1 rate from tau; no kp entered. citation as given by the JPCC 2017 paper (ref 25)')
add(source='J. Phys. Chem. Lett. 2019, 10, 310 (Kirch, Gmelch, Reineke; TU Dresden)', doi='10.1021/acs.jpclett.8b03668', label='NPB@PMMA (Kirch)',
    name='NPB', smiles=NPB, host='PMMA', doping='2 wt%', state='doped film', atmosphere='N2', temperature_K=298, phi_f=.28, tau_f_ns=1.8, phi_p=.03,
    lambda_p_nm=540, source_loc='main text (yields)', note='tau_p not given in main text, so no kp')

# ---------------- George group (JNCASR) ----------------
add(source='Angew. Chem. Int. Ed. 2020, 59, 9393 (Kuila, George; JNCASR)', doi='10.1002/anie.202002555', label='CS@PVA',
    name='coronene tetracarboxylate potassium salt (CS)',
    smiles='O=C([O-])c1c(C(=O)[O-])c2ccc3ccc4c(C(=O)[O-])c(C(=O)[O-])c5ccc6ccc1c1c2c3c4c5c61.[K+].[K+].[K+].[K+]', smiles_tentative=True,
    host='PVA', doping='2 wt%', state='doped polymer film', atmosphere='air', temperature_K=298, tau_f_ns=10.5, lambda_f_nm=437, phi_p=.234, tau_p_s=2.46,
    lambda_p_nm=532, phi_f_for_kp=0.0, source_loc='text, Fig. 2c, Table S1',
    note='carboxylate positions (1,2,7,8) and K+ counterion assumed; tau_f is in water; Phi_f of film not given (fluorescence weak, ISC said efficient) so kp estimate uses Phi_isc=1 (lower bound)')
G22 = 'Chem. Sci. 2022, 13, 10011 (... George; JNCASR)'; G22D = '10.1039/d2sc03343g'
for d, dn, pp, ppv, tp, lp in [('D1', '1,4-diiodo-2,3,5,6-tetramethylbenzene', .46, .71, 22.02e-6, 520), ('D2', '1,2-diiodo-3,4,5,6-tetramethylbenzene', .43, .65, 12.24e-6, 528),
                              ('D3', '1,2-diiodo-4,5-dimethylbenzene', .42, None, None, None), ('D4', '1-bromo-4-iodobenzene', .52, .70, .38e-3, 500),
                              ('D5', '1,4-dibromobenzene', .11, .16, None, None)]:
    add(source=G22, doi=G22D, label=f'PmDI+{d}', name=f'pyromellitic diimide (N-alkyl, not named in text) : {dn} 1:1 cocrystal', smiles='',
        host='1:1 donor-acceptor cocrystal', state='CT cocrystal', atmosphere='air', temperature_K=298, phi_p=pp, tau_p_s=tp, lambda_p_nm=lp, phi_f_for_kp=0.0,
        source_loc='main text, Fig. 3/5', note=(f'Phi_p vacuum {ppv}; ' if ppv else '') + ('3LE (PmDI-centred) phosphorescence; ' if d == 'D4' else 'charge-transfer phosphorescence (external heavy atom); ') +
        'PmDI N-substituent in ESI only (no SMILES); tau atmosphere not stated; kp estimate assumes Phi_isc=1')
G23 = 'Chem. Sci. 2023, 14, 12548 (Kongasseri ... George; JNCASR)'; G23D = '10.1039/d3sc04001a'
for d, dn, ds, pp, tp, tpv, lp in [('D1', '1,2-dibromo-4,5-dimethoxybenzene', 'COc1cc(Br)c(Br)cc1OC', .45, 95.10e-6, 96.97e-6, 515),
                                   ('D2', '1,2-diiodo-4,5-dimethoxybenzene', 'COc1cc(I)c(I)cc1OC', .06, 1.51e-6, 2.54e-6, 555),
                                   ('D3', '1,2-dibromo-4,5-bis(methylsulfanyl)benzene', 'CSc1cc(Br)c(Br)cc1SC', .14, .22e-6, .23e-6, 595)]:
    add(source=G23, doi=G23D, label=f'A-{d}', name=f"N,N'-bis(2-ethylhexyl)pyromellitic diimide : {dn} 1:1 cocrystal", smiles=f'{PMDI_EH}.{ds}',
        host='1:1 donor-acceptor cocrystal', state='CT cocrystal', atmosphere='air', temperature_K=298, phi_p=pp, tau_p_s=tp, lambda_p_nm=lp, phi_f_for_kp=0.0,
        source_loc='main text (Phi), ESI Table S1 (tau_avg), S2-S4 (air/vacuum)',
        note=f'charge-transfer phosphorescence; tau vacuum {tpv} s; ' + ('minor TADF contribution; ' if d == 'D3' else '') + 'SMILES is the two-component cocrystal; kp estimate assumes Phi_isc=1')

# ---------------- Marder / Ji / Marian (Wuerzburg) ----------------
M20 = 'Angew. Chem. Int. Ed. 2020, 59, 17137 (Wu ... Ji, Marder; Wuerzburg)'; M20D = '10.1002/anie.202007610'
for lab, nm, smi, tent, pf, kr, pp, tp, tp77, lp in [
        ('1', 'bis(2,6-dimethylphenyl)phenylborane', f'B(c1ccccc1)({XYL})' + XYL, True, .034, 2e7, .003, .68, 1.45, 524),
        ('2', 'bis(2,6-dimethylphenyl)(2-methylphenyl)borane', f'B(c1ccccc1C)({XYL})' + XYL, True, .069, 4e7, None, None, 1.57, None),
        ('3', 'tris(2,6-dimethylphenyl)borane', f'B({XYL})({XYL})' + XYL, False, .17, 1e8, .012, .48, 1.48, 575),
        ('4', 'trimesitylborane', 'Cc1cc(C)c(B(c2c(C)cc(C)cc2C)c2c(C)cc(C)cc2C)c(C)c1', True, .063, 4e7, None, None, 1.36, None)]:
    add(source=M20, doi=M20D, label=f'TAB-{lab} crystal', name=nm, smiles=smi, smiles_tentative=tent, host='neat crystal', state='crystal', atmosphere='air', temperature_K=298,
        phi_f=pf, kr_S=kr, phi_p=pp, tau_p_s=tp, lambda_p_nm=lp, source_loc='Table 1',
        note=(f'tau_p biexp 0.09 s (21%)/0.68 s (79%), major used; ' if lab == '1' else '') + ('no RTP detected in crystal; ' if pp is None else '') +
             f'77 K MCH glass tau_p {tp77} s; computed kISC ~1e7; ' + ('structure of 1/2 inferred from methyl count and aryl groups in text; ' if tent and lab in '12' else '') + '')
M22 = 'Chem. Eur. J. 2022, 28, e202200525 (Wu, Dinkelbach ... Marian, Marder)'; M22D = '10.1002/chem.202200525'
for iso, smi, pf, tf, kr, pp, tp, tpn, lp, kpc in [
        ('o', 'Brc1ccccc1B(c1c(C)cccc1C)c1c(C)cccc1C', .002, 3.2, 1e5, .013, None, 'dual phosphorescence: T1M 0.3 ms(34%)/0.8 ms(66%), T1A 13 ms(22%)/234 ms(78%); no single kp', '446,477 / 517,562', None),
        ('m', 'Brc1cccc(c1)B(c1c(C)cccc1C)c1c(C)cccc1C', .007, 6.0, 3e5, .031, .114, 'tau_p 64 ms (67%) / 215 ms (33%); amplitude-weighted mean 0.114 s used', '506,539', 5),
        ('p', 'Brc1ccc(cc1)B(c1c(C)cccc1C)c1c(C)cccc1C', .024, 2.9, 8e6, .020, .292, 'tau_p 90 ms (30%) / 378 ms (70%); amplitude-weighted mean 0.292 s used', '547', 1)]:
    add(source=M22, doi=M22D, label=f'{iso}-BrTAB crystal', name=f'({ {"o":"2","m":"3","p":"4"}[iso] }-bromophenyl)bis(2,6-dimethylphenyl)borane'.replace("{ ", "{").replace(" }", "}"),
        smiles=smi, host='neat crystal', state='crystal', atmosphere='air', temperature_K=298, phi_f=pf, tau_f_ns=tf, kr_S=kr, phi_p=pp, tau_p_s=tp, lambda_p_nm=lp,
        kp_calc=kpc, source_loc='Table 1', note=tpn + '; hexane Phi_f ' + {'o': '0.035', 'm': '0.014', 'p': '0.012'}[iso] + '; kp_calc from text (Marian)')

# ---------------- Bryce / Dias / Penfold (Durham) ----------------
B18 = 'J. Mater. Chem. C 2018 (Huang, Ward ... Penfold, Bryce, Dias; Durham)'; B18D = '10.1039/c8tc02987c'
for lab, ptz, pf, tf, kf, kisc, pp, tp, ft, extra in [
        ('DPTZ-DBT', PTZ, .06, 12.60, 5e6, 7e7, .60, .047, .85, 'mono-exponential tau_p'),
        ('DPTZ-Me-DBT', PTZ_Me, .03, .60, 5.0e7, 1.26e9, .01, .0263, .75, 'tau_p 6 ms (30%) / 35 ms (70%), mean 0.0263 s used; T1 2.60 eV (PTZ-Me), T2 2.88 eV (DBT)'),
        ('DPTZ-iPr-DBT', PTZ_iPr, .04, .65, 6.1e7, 1.11e9, .02, None, .72, 'tau_p biexponential, not given numerically'),
        ('DPTZ-tBu-DBT', PTZ_tBu, .03, .67, 4.5e7, 6.9e8, .02, .085, .47, '>91% long component')]:
    add(source=B18, doi=B18D, label=lab, name=f'2,8-bis(phenothiazin-10-yl)dibenzothiophene ({lab})', smiles=dbt28(ptz),
        host='Zeonex', state='doped film', atmosphere='vacuum (RTP decays)', temperature_K=298, phi_f=pf, tau_f_ns=tf, kr_S=kf, kISC=kisc, phi_p=pp, tau_p_s=tp,
        lambda_p_nm=540 if lab != 'DPTZ-iPr-DBT' else None, phi_isc=ft, phi_isc_method='triplet yield in toluene (Table 2), applied to Zeonex film',
        source_loc='Table 1 (Zeonex), Table 2 (toluene Phi_T), text/Fig. 8 (tau_p)', note=extra + '; doping not stated; 1-alkyl on each PTZ')

# ---------------- Tani / Miyata (Osaka / Kyushu) : 1,2-diketones, kp reported ----------------
T24 = 'Chem. Sci. 2024 (Ou ... Miyata, Tani; Osaka/Kyushu)'; T24D = '10.1039/d4sc02841d'
TS = {'1a': ('1,2-bis(3-bromothiophen-2-yl)ethane-1,2-dione', 'O=C(C(=O)c1sccc1Br)c1sccc1Br'),
      '1b': ('1,2-bis[3-bromo-5-(triisopropylsilyl)thiophen-2-yl]ethane-1,2-dione', f'O=C(C(=O)c1c(Br)cc({TIPS})s1)c1c(Br)cc({TIPS})s1'),
      '1c': ('1,2-bis[3-bromo-5-(tributylsilyl)thiophen-2-yl]ethane-1,2-dione', f'O=C(C(=O)c1c(Br)cc({SIBU3})s1)c1c(Br)cc({SIBU3})s1'),
      '2a': ('3-bromothiophene-2-carbaldehyde', 'O=Cc1sccc1Br'),
      '2b': ('3-bromo-5-(triisopropylsilyl)thiophene-2-carbaldehyde', f'O=Cc1c(Br)cc({TIPS})s1'),
      '3a': ('1,2-di(thiophen-2-yl)ethane-1,2-dione', 'O=C(C(=O)c1cccs1)c1cccs1'),
      '3b': ('1,2-bis[5-(triisopropylsilyl)thiophen-2-yl]ethane-1,2-dione', f'O=C(C(=O)c1ccc({TIPS})s1)c1ccc({TIPS})s1')}
for c, atm, conc, pp, tp, kp, knr in [('1a', 'Ar', 10, .382, 72.7, 5300, 8500), ('1a', 'air', 10, .026, 4.83, 5400, 200000), ('1b', 'Ar', 4.4, .246, 49.3, 5000, 15000),
                                       ('1b', 'air', 4.4, .025, 5.05, 5000, 190000), ('1c', 'Ar', 10, .170, 37.7, 4500, 22000), ('1c', 'air', 10, .021, 4.85, 4300, 200000),
                                       ('2a', 'Ar', 2600, .0008, 10.6, 75, 94000), ('2b', 'Ar', 500, .0022, 26.2, 84, 38000), ('3a', 'Ar', 100, .0020, 15.7, 130, 64000),
                                       ('3b', 'Ar', 5.0, .012, 37.5, 320, 26000)]:
    add(source=T24, doi=T24D, label=f'{c} cyclohexane {atm}', name=TS[c][0], smiles=TS[c][1], host=f'cyclohexane {conc} uM', state='solution', atmosphere=atm, temperature_K=298,
        phi_p=pp, tau_p_s=tp * 1e-6, kp_reported=kp, knr_reported=knr, kp_calc={'1a': 5400, '2a': 9, '3a': 71}.get(c) if atm == 'Ar' else None,
        lambda_p_nm={'1a': 560, '1b': 568, '1c': 568}.get(c), source_loc='ESI Table S2; main text Fig. 3c',
        note='kp = Phi_p/tau_p with Phi_isc = 1 assumed (ISC 7.9 ps for 1a by fsTA); relative Phi_p vs quinine sulfate' + ('; air knr includes O2 quenching' if atm == 'air' else ''))
for c, host, pp, tp, lp in [('1a', 'PMMA', .54, 107.8, 555), ('1b', 'PMMA', .48, 116.3, 563), ('1b', 'Zeonex', .24, 83.9, 567), ('1b', 'polystyrene', .19, 77.4, 567),
                            ('1b', 'PVF', .38, 115.2, 563), ('1b', 'PLA', .18, 77.6, 568), ('1b', 'PVP', .18, 63.4, 570), ('1c', 'PMMA', .40, 87.8, 563)]:
    add(source=T24, doi=T24D, label=f'{c}@{host}', name=TS[c][0], smiles=TS[c][1], host=host, doping='5 wt%', state='doped polymer film', atmosphere='air', temperature_K=298,
        phi_p=pp, tau_p_s=tp * 1e-6, lambda_p_nm=lp, phi_f_for_kp=0.0, source_loc='ESI Table S4',
        note='integrating-sphere Phi_p (best film; average lower); no fluorescence; kp estimate assumes Phi_isc=1')
add(source=T24, doi=T24D, label='1c crystal', name=TS['1c'][0], smiles=TS['1c'][1], host='neat crystal', state='crystal', atmosphere='air', temperature_K=298,
    phi_p=.505, tau_p_s=79.2e-6, lambda_p_nm=570, kp_reported=6000, source_loc='main text Fig. 3g-i; ESI Sec. 4 Fig. S25', note='kp printed in main text (Phi_isc=1)')
add(source='literature value cited in ' + T24, doi=T24D, label='benzil (lit.)', name='benzil', smiles='O=C(C(=O)c1ccccc1)c1ccccc1', host='solution (see original ref.)', state='solution',
    temperature_K=298, phi_p=.0031, tau_p_s=80e-6, kp_reported=39, knr_reported=12000, source_loc='ESI Table S1 entry R2', note='secondary value; original reference in ESI Table S1')

# ---------------- Xiang Ma (ECUST) : thiochromanones, kp reported ----------------
X25 = 'Chem. Sci. 2025, 16 (Ma, Cong, Sun, Ma X.; ECUST)'; X25D = '10.1039/d5sc02149a'
for lab, lf, tf, tp, plqy, fisc, kisc, kp, knr, lp in [('MTO-1', 423, 2.34, .02192, .696, .99999, 1.50e10, 31.75, 13.87, 488), ('MTO-2', None, 1.46, .01028, .477, .99995, 1.75e10, 46.40, 50.88, 470),
                                                      ('MTO-3', None, 1.44, .01177, .488, .99996, 2.05e10, 41.46, 43.50, 464), ('MTO-4', 435, 2.47, .01200, .027, .99995, 2.55e10, 2.25, 81.08, 468)]:
    add(source=X25, doi=X25D, label=f'{lab}@PVA', name=f'methyl-thiochroman-4-one isomer {lab} (methyl position in Scheme 1 / ESI)', smiles='',
        host='PVA', state='doped polymer film', atmosphere='air', temperature_K=297, lambda_f_nm=lf, tau_f_ns=tf, phi_p=plqy, tau_p_s=tp, lambda_p_nm=lp,
        phi_isc=fisc, phi_isc_method='paper (kISC-based)', kISC=kisc, kp_reported=kp, knr_reported=knr, source_loc='Table 1',
        note='phi_p column holds total PLQY (MTO-1..3 essentially pure phosphorescence; MTO-4 fluorescence-dominated, so its kp is suspect); doping not stated; methyl positions (5/6/7/8) need ESI before SMILES')

# ---------------- Yi-Lin Wu / Wasielewski (Cardiff/Northwestern) : NTE crystals ----------------
Z20 = 'Chem. Sci. 2021 (Zhou ... Wasielewski, Wu; Cardiff/Northwestern)'; Z20D = '10.1039/d0sc04646a'
NTE = {'Br1NTE': ('tetraethyl 2-bromonaphthalene-1,4,5,8-tetracarboxylate', 'CCOC(=O)c1c(Br)cc(C(=O)OCC)c2c(C(=O)OCC)ccc(C(=O)OCC)c12', True),
       'Br2NTE': ('tetraethyl 2,6-dibromonaphthalene-1,4,5,8-tetracarboxylate', 'CCOC(=O)c1c(Br)cc(C(=O)OCC)c2c(C(=O)OCC)c(Br)cc(C(=O)OCC)c12', False),
       'Br4NTE': ('tetraethyl 2,3,6,7-tetrabromonaphthalene-1,4,5,8-tetracarboxylate', 'CCOC(=O)c1c(Br)c(Br)c(C(=O)OCC)c2c(C(=O)OCC)c(Br)c(Br)c(C(=O)OCC)c12', False),
       'Br0NTE': ('tetraethyl naphthalene-1,4,5,8-tetracarboxylate', 'CCOC(=O)c1ccc(C(=O)OCC)c2c(C(=O)OCC)ccc(C(=O)OCC)c12', False)}
for lab, tp, pp, tsol in [('Br1NTE', 1.53e-3, .014, 1.42e-3), ('Br2NTE', 1.94e-3, .196, .50e-3), ('Br4NTE', 1.11e-3, .093, .0121e-3), ('Br0NTE', None, None, 29.1e-3)]:
    add(source=Z20, doi=Z20D, label=f'{lab} crystal' if pp else f'{lab} CH2Cl2', name=NTE[lab][0], smiles=NTE[lab][1], smiles_tentative=NTE[lab][2],
        host='neat crystalline powder' if pp else 'deaerated CH2Cl2', state='crystal' if pp else 'solution', temperature_K=298, phi_p=pp, tau_p_s=tp, phi_f_for_kp=0.0 if pp else None,
        source_loc='Table 1', note=f'T1 lifetime in deaerated CH2Cl2 (transient absorption) {tsol} s; no fluorescence detected so Phi_isc~1 assumed; Phi_p +/-20%; emission 500-700 nm' +
        ('; Br position in Br1NTE assumed 2' if lab == 'Br1NTE' else ''))

# ---------------- Chi / Bryce (SYSU / Durham) ----------------
C16 = 'Angew. Chem. Int. Ed. 2016, 55, 2181 (Yang ... Chi, Bryce; SYSU/Durham)'; C16D = '10.1002/anie.201509224'
for lab, nm, smi, tent, pp, tp, extra in [
        ('Cz-BP', '4-(9H-carbazol-9-yl)benzophenone', f'O=C(c1ccccc1)c1ccc(-{CZ})cc1', False, .003, .49, 'tau_f 2.5 ns; RTP 570/624 nm; 77 K dilute solution tau ~90 ms'),
        ('BCz-BP', '(4-bromophenyl)[4-(carbazol-9-yl)phenyl]methanone (assumed)', f'O=C(c1ccc(Br)cc1)c1ccc(-{CZ})cc1', True, .05, .28, 'Br position ambiguous in text ("para to carbonyl")'),
        ('BCz-DPS', '9-[4-(4-bromophenylsulfonyl)phenyl]carbazole (assumed)', f'O=S(=O)(c1ccc(Br)cc1)c1ccc(-{CZ})cc1', True, .06, .12, 'structure not named in text')]:
    add(source=C16, doi=C16D, label=f'{lab} crystal', name=nm, smiles=smi, smiles_tentative=tent, host='neat crystal', state='crystal', atmosphere='air', temperature_K=300,
        phi_p=pp, tau_p_s=tp, lambda_p_nm=570 if lab == 'Cz-BP' else None, phi_f_for_kp=0.0, source_loc='main text, Fig. 2',
        note=extra + '; Phi_f not given so kp estimate assumes Phi_isc=1')

# ---------------- He / Li (JACS Au 2021) : through-space SOC xanthene D-A ----------------
J21 = 'JACS Au 2021, 1, 1694 (Yu ... Li X.-G., He Z.)'; J21D = '10.1021/jacsau.1c00290'
XAN = 'CC1(C)c2cccc({a})c2Oc2c(N3c4ccccc4Sc4ccccc43)cccc21'
for lab, acc, accn, plqy, p, f, tf, tp, kisc in [('XPT', '-c3ccc4sc5ccccc5c4c3', 'dibenzo[b,d]thiophen-2-yl', .0425, 31, 1, 1.41, 5.00e-3, 7.1e8),
                                                 ('XPF', '-c3ccc4oc5ccccc5c4c3', 'dibenzo[b,d]furan-2-yl', .0202, 6.4, 1, 1.03, 1.12e-3, 9.7e8),
                                                 ('XPC', '-n3c4ccccc4c4ccccc43', '9H-carbazol-9-yl', .0353, 125, 1, .83, 15.18e-3, 1.2e9)]:
    add(source=J21, doi=J21D, label=f'{lab} crystal', name=f'10-(5-({accn})-9,9-dimethyl-9H-xanthen-4-yl)-10H-phenothiazine', smiles=XAN.format(a=acc),
        host='neat crystal powder', state='crystal', temperature_K=298, phi_f=round(plqy * f / (p + f), 5), tau_f_ns=tf, kISC=kisc, phi_p=round(plqy * p / (p + f), 5), tau_p_s=tp,
        lambda_p_nm={'XPT': 514, 'XPF': 510, 'XPC': 513}[lab], source_loc='Table 1', note=f'Phi_p and Phi_f split from PLQY {plqy} with P:F {p}:{f}; atmosphere not stated' +
        ('; tau 2.6 ms (34%)/6.2 ms (66%), 77 K tau 77 ms' if lab == 'XPT' else ''))

# ---------------- Tang / Zhao (HKUST) : intramolecular TTET, Nat. Commun. 2019 ----------------
Z19 = 'Nat. Commun. 2019, 10, 1595 (Zhao W. ... Tang B. Z.; HKUST)'; Z19D = '10.1038/s41467-019-09561-8'
for lab, desc, pf, tf, pp, tp in [('CZ-DBF', 'carbazole N-linked to dibenzofuran', .432, 12.2, .143, .65), ('CZ-DBT', 'carbazole N-linked to dibenzothiophene', .282, 12.3, .101, .45),
                                  ('CZ-DBFBr', 'carbazole N-linked to bromodibenzofuran', .318, 8.0, .412, .54), ('CZ-DBTBr', 'carbazole N-linked to bromodibenzothiophene', .223, 8.1, .121, .42)]:
    add(source=Z19, doi=Z19D, label=f'{lab} crystal', name=f'{lab} ({desc}; attachment/Br positions in Fig. 2a only)', smiles='', host='neat crystalline powder', state='crystal',
        atmosphere='ambient', temperature_K=298, phi_f=pf, tau_f_ns=tf, phi_p=pp, tau_p_s=tp, lambda_p_nm=550, source_loc='Results text on Fig. 3a-f',
        note='persistent RTP via intramolecular TTET to the CZ unit; kISC > 5.15e7 s-1 and S1-T1 0.17-0.23 eV (not per compound); S1/T1 energies in SI Tables 1,3')

R = rows + R
