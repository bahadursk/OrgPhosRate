"""Literature records (literature_records.py) -> data/extraction/literature_table.csv with RDKit validation.
kp_reported = value printed by the paper; kp_est = Phi_p/((1-Phi_f)*tau_p) computed here, or Phi_p/(Phi_isc*tau_p) when Phi_isc was measured.
kp_best/kp_source = the value used downstream and whether it is reported / derived (measured Phi_isc) / estimate (Phi_isc = 1-Phi_f)."""
import csv, os, sys
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, inchi
D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
from literature_records import R as rows

cols=['source','doi','label','name','smiles','smiles_status','canonical_smiles','inchikey','formula','mw','heavy_atoms','n_aromatic_rings','n_rot_bonds','tpsa','n_N','n_O','n_S','n_Br','n_Si',
      'host','doping','state','atmosphere','temperature_K','phi_f','tau_f_ns','lambda_f_nm','kr_S','kISC','phi_isc','phi_isc_method','phi_p','tau_p_s','lambda_p_nm',
      'kp_reported','knr_reported','kp_est','kp_est_method','kp_best','kp_source','knr_T_est','kp_calc','ET1_eV','ES1_eV','source_loc']
out=[]
for r in rows:
    r=dict(r); tent=r.pop('smiles_tentative',False); pf_kp=r.pop('phi_f_for_kp',None)
    o={c:'' for c in cols}; o.update({k:('' if v is None else v) for k,v in r.items()})
    m=Chem.MolFromSmiles(r['smiles']) if r.get('smiles') else None
    if r.get('smiles') and m is None: raise SystemExit('bad SMILES: '+r['label'])
    if m:
        el=lambda z: sum(1 for a in m.GetAtoms() if a.GetAtomicNum()==z)
        o.update(smiles_status='tentative' if tent else 'valid',canonical_smiles=Chem.MolToSmiles(m),inchikey=inchi.MolToInchiKey(m),formula=rdMolDescriptors.CalcMolFormula(m),mw=round(Descriptors.MolWt(m),2),
          heavy_atoms=m.GetNumHeavyAtoms(),n_aromatic_rings=rdMolDescriptors.CalcNumAromaticRings(m),n_rot_bonds=rdMolDescriptors.CalcNumRotatableBonds(m),tpsa=round(rdMolDescriptors.CalcTPSA(m),1),
          n_N=el(7),n_O=el(8),n_S=el(16),n_Br=el(35),n_Si=el(14))
    else: o['smiles_status']='missing'
    pp,tp=r.get('phi_p'),r.get('tau_p_s')
    if r.get('kp_reported') not in (None,''):
        o['kp_best']=r['kp_reported']; o['kp_source']='reported'
    elif pp and tp and r.get('phi_isc'):
        o['kp_est']=round(pp/(r['phi_isc']*tp),4); o['kp_est_method']='Phi_p/(Phi_isc*tau_p), Phi_isc measured ('+r.get('phi_isc_method','')+')'
        o['kp_best']=o['kp_est']; o['kp_source']='derived'
    elif pp and tp and (r.get('phi_f') is not None or pf_kp is not None):
        pf=r.get('phi_f') if r.get('phi_f') is not None else pf_kp
        o['kp_est']=round(pp/((1-pf)*tp),4); o['kp_est_method']='Phi_p/((1-Phi_f)*tau_p), Phi_isc assumed = 1-Phi_f'+(' (Phi_f taken as 0)' if r.get('phi_f') is None else '')
        o['kp_best']=o['kp_est']; o['kp_source']='estimate'
    if o['kp_best']!='' and tp and o['knr_reported']=='':
        o['knr_T_est']=round(max(1/tp-float(o['kp_best']),0),4)
    for k,v in o.items():
        if isinstance(v,float): o[k]=float('%.6g'%v)
    out.append(o)
with open(os.path.join(D,'..','..','data','extraction','literature_table.csv'),'w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore'); w.writeheader(); w.writerows(out)
print(len(out),'rows;',sum(1 for o in out if o['kp_best']!=''),'with kp;',sum(1 for o in out if o['smiles_status'] in('valid','tentative')),'with SMILES;',
      {k:sum(1 for o in out if o['kp_source']==k) for k in ('reported','derived','estimate')})
